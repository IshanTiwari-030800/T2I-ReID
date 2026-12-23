"""Visibility-aware deformable slot retrieval (plain module, not nbdev-generated).

Image branch (text-free, so gallery features are computed once and cached):
  CLIP ViT -> CLS g and patch map F -> K image-conditioned slots, L layers of
  [slot self-attention -> deformable cross-attention on F (Deformable-DETR style, iterative reference refinement) -> FFN]
  -> slot embeddings s_k (L2-normalised) and visibility v_k = sigmoid(MLP(q_k)).
Text branch: CLIP EOT -> t; phrase p_j = proj(mean of contextual tokens over the phrase span), L2-normalised.
Score: S = cos(t, g) + lambda * S_phrase (see `phrase_scores` / `pair_scores`).
"""

import math

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .models import encode_text_tokens

__all__ = ['SlotRetrieval', 'phrase_scores', 'aggregate_phrase_scores']


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(eps, 1 - eps)
    return torch.log(x / (1 - x))


class MLP(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.gelu(x)
        return x


class DeformCrossAttn(nn.Module):
    """Multi-scale deformable attention (Deformable DETR) for K slot queries over L feature levels, via grid_sample.
    Offsets and weights come from the query only; values from the image only."""

    def __init__(self, dim=512, n_heads=8, n_levels=1, n_points=4):
        super().__init__()
        self.h, self.l, self.m, self.d = n_heads, n_levels, n_points, dim // n_heads
        self.sampling_offsets = nn.Linear(dim, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(dim, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(dim, dim)
        self.output_proj = nn.Linear(dim, dim)
        self._reset()

    def _reset(self):
        nn.init.zeros_(self.sampling_offsets.weight)
        theta = torch.arange(self.h, dtype=torch.float32) * (2 * math.pi / self.h)
        grid = torch.stack([theta.cos(), theta.sin()], -1)
        grid = (grid / grid.abs().max(-1, keepdim=True)[0]).view(self.h, 1, 1, 2).repeat(1, self.l, self.m, 1)
        for i in range(self.m):
            grid[:, :, i] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid.view(-1))
        nn.init.zeros_(self.attention_weights.weight), nn.init.zeros_(self.attention_weights.bias)
        nn.init.xavier_uniform_(self.value_proj.weight), nn.init.zeros_(self.value_proj.bias)
        nn.init.xavier_uniform_(self.output_proj.weight), nn.init.zeros_(self.output_proj.bias)

    def forward(self, q, ref, levels):
        """q [B, K, D]; ref [B, K, 2] (x, y) in [0, 1]; levels: list of [B, D, Hl, Wl] feature maps.
        Returns out [B, K, D], locations [B, K, H, L, M, 2] in [0, 1], weights [B, K, H, L, M]."""
        B, K, _ = q.shape
        off = self.sampling_offsets(q).view(B, K, self.h, self.l, self.m, 2)
        wh = torch.tensor([[f.shape[-1], f.shape[-2]] for f in levels], device=q.device, dtype=off.dtype)  # (W, H)
        loc = ref[:, :, None, None, None, :] + off / wh[None, None, None, :, None, :]
        w = self.attention_weights(q).view(B, K, self.h, self.l * self.m).softmax(-1).view(B, K, self.h, self.l, self.m)
        out = 0
        for li, f in enumerate(levels):
            v = self.value_proj(rearrange(f, 'b d y x -> b y x d'))
            v = rearrange(v, 'b y x (h d) -> (b h) d y x', h=self.h)
            grid = rearrange(2 * loc[:, :, :, li] - 1, 'b k h m xy -> (b h) k m xy')
            s = F.grid_sample(v, grid.to(v.dtype), mode='bilinear', padding_mode='zeros', align_corners=False)  # [(B H), d, K, M]
            out = out + (s * rearrange(w[:, :, :, li], 'b k h m -> (b h) 1 k m').to(s.dtype)).sum(-1)
        out = rearrange(out, '(b h) d k -> b k (h d)', b=B)
        return self.output_proj(out), loc, w


class SlotLayer(nn.Module):
    def __init__(self, dim, n_heads, n_levels, n_points, ffn_ratio=4, dropout=0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attn = DeformCrossAttn(dim, n_heads, n_levels, n_points)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * ffn_ratio), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * ffn_ratio, dim))
        self.norm3 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, ref, levels):
        q = self.norm1(q + self.drop(self.self_attn(q, q, q, need_weights=False)[0]))
        ca, loc, w = self.cross_attn(q, ref, levels)
        q = self.norm2(q + self.drop(ca))
        q = self.norm3(q + self.drop(self.ffn(q)))
        return q, loc, w


class SlotDecoder(nn.Module):
    """K learnable slots conditioned on the image CLS, L layers with iterative reference refinement."""

    def __init__(self, dim=512, num_slots=8, num_layers=3, n_heads=8, n_levels=1, n_points=4, dropout=0.0):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(num_slots, dim) * 0.02)
        self.cond = MLP([dim, dim, dim])
        # initial reference points, sigmoid space: spread over the image (uniform in [0.15, 0.85]^2)
        self.ref_logit = nn.Parameter(inverse_sigmoid(torch.rand(num_slots, 2) * 0.7 + 0.15))
        self.layers = nn.ModuleList(SlotLayer(dim, n_heads, n_levels, n_points, dropout=dropout) for _ in range(num_layers))
        self.ref_heads = nn.ModuleList(MLP([dim, dim, dim, 2]) for _ in range(num_layers))
        for h in self.ref_heads:
            nn.init.zeros_(h.layers[-1].weight), nn.init.zeros_(h.layers[-1].bias)

    def forward(self, g, levels):
        B = g.shape[0]
        q = self.queries[None] + self.cond(g)[:, None]
        ref = self.ref_logit.sigmoid()[None].expand(B, -1, -1)
        locs, weights, refs = [], [], []
        for layer, head in zip(self.layers, self.ref_heads):
            q, loc, w = layer(q, ref, levels)
            new_ref = (inverse_sigmoid(ref) + head(q).float()).sigmoid()
            locs.append(loc), weights.append(w), refs.append(new_ref)
            ref = new_ref.detach()
        return q, locs, weights, refs


class SlotRetrieval(nn.Module):

    pairwise = False

    def __init__(self, clip_model, num_classes, embed_dim=512, num_slots=8, num_layers=3, n_heads=8, n_points=4,
                 multi_scale=False, mid_layer=8, dropout=0.0):
        super().__init__()
        self.clip = clip_model.float()
        self.clip.logit_scale.requires_grad_(False)                    # unused by the losses here
        self.multi_scale, self.mid_layer = multi_scale, mid_layer
        width = self.clip.visual.conv1.out_channels
        if multi_scale:
            self.mid_proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, embed_dim))
        self.decoder = SlotDecoder(embed_dim, num_slots, num_layers, n_heads, 2 if multi_scale else 1, n_points, dropout)
        self.slot_proj = nn.Linear(embed_dim, embed_dim)
        self.vis_head = MLP([embed_dim, embed_dim // 2, 1])
        self.phrase_proj = nn.Linear(embed_dim, embed_dim)
        with torch.no_grad():                                           # phrases start as CLIP token means
            self.phrase_proj.weight.copy_(torch.eye(embed_dim)), self.phrase_proj.bias.zero_()
        self.classifier = nn.Linear(embed_dim, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.001), nn.init.zeros_(self.classifier.bias)

    # ---- image branch (no text) ----
    def _visual_tokens(self, image):
        v = self.clip.visual
        x = v.conv1(image.type(self.clip.dtype))
        grid = x.shape[-2]                                              # rows; width follows from the token count
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1) + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x).permute(1, 0, 2)
        mid = None
        for i, blk in enumerate(v.transformer.resblocks):
            x = blk(x)
            if self.multi_scale and i + 1 == self.mid_layer:
                mid = x.permute(1, 0, 2)
        x = v.ln_post(x.permute(1, 0, 2)) @ v.proj                         # [B, 1 + rows * cols, D]
        return x, mid, grid

    def encode_image_full(self, image):
        """-> dict(g [B, D] (unnormalised CLS), s [B, K, D] normalised, v [B, K], locations/weights/refs per layer)."""
        x, mid, grid = self._visual_tokens(image)
        g = x[:, 0]
        levels = [rearrange(x[:, 1:], 'b (y x) d -> b d y x', y=grid)]
        if mid is not None:
            levels.append(rearrange(self.mid_proj(mid[:, 1:]), 'b (y x) d -> b d y x', y=grid))
        q, locs, weights, refs = self.decoder(g, levels)
        s = F.normalize(self.slot_proj(q).float(), dim=-1)
        v = self.vis_head(q).squeeze(-1).float().sigmoid()
        return {'g': g, 's': s, 'v': v, 'locations': locs, 'weights': weights, 'refs': refs}

    def encode_image(self, image):
        return self.encode_image_full(image)['g']

    # ---- text branch ----
    def encode_text_full(self, caption, phrase_cap, phrase_span):
        """-> t [B, D] (EOT, unnormalised) and phrases p [J, D] (normalised); phrase j = mean of caption
        phrase_cap[j]'s token features over [span0, span1)."""
        tokens = encode_text_tokens(self.clip, caption)                    # [B, 77, D]
        t = tokens[torch.arange(len(caption), device=caption.device), caption.argmax(-1)]
        if len(phrase_cap) == 0:
            return t, tokens.new_zeros(0, tokens.shape[-1]).float()
        pos = torch.arange(tokens.shape[1], device=tokens.device)
        mask = ((pos[None] >= phrase_span[:, :1]) & (pos[None] < phrase_span[:, 1:])).to(tokens.dtype)  # [J, 77]
        pooled = torch.einsum('jl,jld->jd', mask, tokens[phrase_cap]) / mask.sum(1, keepdim=True)
        return t, F.normalize(self.phrase_proj(pooled).float(), dim=-1)

    def forward(self, image, caption, phrase_cap, phrase_span):
        out = self.encode_image_full(image)
        out['t'], out['p'] = self.encode_text_full(caption, phrase_cap, phrase_span)
        out['image_logits'], out['text_logits'] = self.classifier(out['g']), self.classifier(out['t'])
        return out

    def encode_text(self, caption):
        return encode_text_tokens(self.clip, caption)[torch.arange(len(caption), device=caption.device), caption.argmax(-1)]


def phrase_scores(p, s, v, tau_a, eps=1e-6):
    """p [J, D], s [N, K, D], v [N, K] -> per (phrase, image): assignment a [J, N, K], dot [J, N, K],
    visibility confidence w [J, N] and phrase_score [J, N]."""
    dot = torch.einsum('jd,nkd->jnk', p.float(), s.float())
    a = (dot / tau_a).softmax(-1)
    av = a * v.float()[None]
    w = av.sum(-1)
    score = (av * dot).sum(-1) / (w + eps)
    return a, dot, w, score


def aggregate_phrase_scores(w, score, phrase_cap, num_captions, eps=1e-6):
    """S_phrase [B, N] = sum_j w_j score_j / (sum_j w_j + eps) over each caption's phrases (0 for captions without)."""
    num = torch.zeros(num_captions, w.shape[1], device=w.device).index_add_(0, phrase_cap, w * score)
    den = torch.zeros(num_captions, w.shape[1], device=w.device).index_add_(0, phrase_cap, w)
    return num / (den + eps)
