"""Experiment 4: query-conditioned pseudo-text tokens (plain module, not nbdev-generated).

Each gallery image is turned into a *pseudo caption*: K soft word embeddings that are fed through CLIP's own text
transformer (as in Pic2Word / SEARLE / textual inversion), so the pseudo text and the real query live in one space and
are compared through a shared MLP head. The pseudo caption is generated *given the query*, so the query decides which
details of the image get described.

Anti-cheating. A generator that sees the query could simply write the query back out. Three guards:
  1. Structure: the pseudo tokens are built only from image values. The query reaches the generator through the
     attention *logits* (which patches a slot reads) and nowhere else: there is no residual, input or value path from
     the query, and the slots start from learned constants.
  2. Grounding loss (loss/losses.py): the pseudo caption of image j must match image j's own caption embedding,
     whichever query it was generated for.
  3. Copy hinge (loss/losses.py): for a query of another vehicle the pseudo caption must be closer to the image's own
     caption than to the query.
Diagnostics (logged): copy_cos, own_cos, cond_shift and the dual_* metrics, which rank with the query-free pseudo caption.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .models import encode_image_tokens, encode_text_tokens

__all__ = ['PseudoTextGenerator', 'encode_pseudo_text', 'PseudoTextMatcher']

SOT, EOT = 49406, 49407                                    # CLIP BPE start / end of text ids


class GeneratorLayer(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio):
        super().__init__()
        self.h = num_heads
        self.ln_s, self.ln_m = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.wq, self.wqc, self.wk, self.wv, self.wo = (nn.Linear(dim, dim) for _ in range(5))
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))

    def split(self, x):                                    # [N, L, D] -> [N, H, L, D/H]
        return x.view(*x.shape[:2], self.h, -1).transpose(1, 2)


class PseudoTextGenerator(nn.Module):

    """K learned slots read the 196 patch tokens of one image. The query only biases *where* each slot reads."""

    def __init__(self, dim=512, num_slots=16, num_heads=8, depth=2, mlp_ratio=2, token_std=0.02):
        super().__init__()
        self.slots = nn.Parameter(0.02 * torch.randn(num_slots, dim))        # same start for every (query, image)
        self.null_cond = nn.Parameter(0.02 * torch.randn(num_slots, dim))    # stands in for the query (image-only text)
        self.image_norm = nn.LayerNorm(dim)
        self.text_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.layers = nn.ModuleList(GeneratorLayer(dim, num_heads, mlp_ratio) for _ in range(depth))
        self.out_norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)
        nn.init.normal_(self.out.weight, std=token_std / math.sqrt(dim))   # LN output has unit variance per dim, so the
        nn.init.zeros_(self.out.bias)                                       # tokens start at CLIP's word-embedding scale

    def condition(self, text_tokens, text_mask):

        """Query summary per slot [Q, K, D]: each slot attends over the caption tokens. Depends on the query only."""

        slots = self.slots.expand(len(text_tokens), -1, -1)
        return self.text_attn(slots, text_tokens, text_tokens, key_padding_mask=~text_mask, need_weights=False)[0]

    def null(self, n):
        return self.null_cond.expand(n, -1, -1)

    def project_image(self, patches):

        """Per-layer keys and values [N, H, 196, D/H] of the patch tokens. Depend on the image only."""

        x = self.image_norm(patches)
        return [(l.split(l.wk(x)), l.split(l.wv(x))) for l in self.layers]

    def forward(self, cond, kv, idx):

        """cond [N, K, D] (query summaries, or null), kv from project_image, idx [N] (image of each pair)
        -> pseudo word embeddings [N, K, D]."""

        s = self.slots.expand(len(cond), -1, -1)
        for l, (k, v) in zip(self.layers, kv):
            q = l.split(l.wq(l.ln_s(s)) + l.wqc(cond))                      # the ONLY place the query enters
            o = F.scaled_dot_product_attention(q, k[idx], v[idx])           # values are image tokens
            s = s + l.wo(o.transpose(1, 2).flatten(2))
            s = s + l.mlp(l.ln_m(s))
        return self.out(self.out_norm(s))


def encode_pseudo_text(clip, tokens):

    """CLIP text transformer on [SOT] + K soft tokens + [EOT] -> EOT feature [N, D], the same readout as a real caption."""

    n, k, d = tokens.shape
    emb = clip.token_embedding.weight[[SOT, EOT]].to(tokens.dtype)
    x = torch.cat([emb[0].expand(n, 1, d), tokens, emb[1].expand(n, 1, d)], dim=1)
    x = (x + clip.positional_embedding[:k + 2].to(x.dtype)).permute(1, 0, 2)
    causal = torch.ones(k + 2, k + 2, dtype=torch.bool, device=x.device).triu(1)
    for blk in clip.transformer.resblocks:
        h = blk.ln_1(x)
        x = x + blk.attn(h, h, h, need_weights=False, attn_mask=causal)[0]
        x = x + blk.mlp(blk.ln_2(x))
    return clip.ln_final(x[-1]) @ clip.text_projection


class SharedHead(nn.Module):

    """Residual MLP applied to both the query feature and the pseudo-text feature. Zero-initialised last layer, so
    training starts at the plain cosine between CLIP features."""

    def __init__(self, dim=512, hidden=1024):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.mlp[-1].weight), nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        return x + self.mlp(self.norm(x))


class PseudoTextMatcher(nn.Module):

    """CLIP + pseudo-text generator + shared head. The score of a (query, image) pair depends on both, so every pair is
    scored separately: B^2 pairs per training batch, Q x G at evaluation (same interface as TextGuidedDeformable)."""

    pairwise = True

    def __init__(self, clip_model, num_classes, embed_dim=512, num_slots=16, num_heads=8, depth=2, mlp_ratio=2,
                 head_hidden=1024):
        super().__init__()
        self.clip = clip_model.float()
        token_std = float(self.clip.token_embedding.weight.float().std())
        self.generator = PseudoTextGenerator(embed_dim, num_slots, num_heads, depth, mlp_ratio, token_std)
        self.head = SharedHead(embed_dim, head_hidden)
        self.classifier = nn.Linear(embed_dim, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.001)
        nn.init.zeros_(self.classifier.bias)
        self.checkpoint_pairs = 0            # training only: score the B^2 pairs in chunks under activation checkpointing

    def encode_image(self, image):
        return encode_image_tokens(self.clip, image)                          # [B, 197, D]

    def encode_text(self, caption):

        """tokens [B, 77, D], padding mask [B, 77], EOT feature [B, D], per-slot query summary [B, K, D]."""

        tokens = encode_text_tokens(self.clip, caption)
        eot = caption.argmax(dim=-1)
        mask = torch.arange(caption.shape[1], device=caption.device)[None] <= eot[:, None]
        return tokens, mask, tokens[torch.arange(len(caption), device=caption.device), eot], \
            self.generator.condition(tokens, mask)

    def prepare_gallery(self, image_tokens):
        return self.generator.project_image(image_tokens[:, 1:])

    def pseudo_feats(self, cond, kv, idx):
        return encode_pseudo_text(self.clip, self.generator(cond, kv, idx))

    def score_pairs(self, text, image_tokens, ti, ij, values=None):

        """Pairs (query ti[k], image ij[k]) -> 'score' [N] and 'pseudo_feat' [N, D] (the pseudo caption's EOT feature)."""

        if values is None:
            values = self.prepare_gallery(image_tokens)
        p = self.pseudo_feats(text[3][ti], values, ij)
        score = F.cosine_similarity(self.head(text[2][ti]).float(), self.head(p).float(), dim=-1)
        return {'score': score, 'pseudo_feat': p}

    def dual_sim(self, text, image_tokens, chunk=512):

        """Query-free ranking [Q, G]: cosine of the head-projected query and the image-only pseudo caption."""

        kv = self.prepare_gallery(image_tokens)
        p0 = torch.cat([self.pseudo_feats(self.generator.null(len(i)), kv, i)
                        for i in torch.arange(len(image_tokens), device=image_tokens.device).split(chunk)])
        return F.normalize(self.head(text[2]).float(), dim=-1) @ F.normalize(self.head(p0).float(), dim=-1).t()

    def forward(self, image, caption):

        image_tokens, text = self.encode_image(image), self.encode_text(caption)
        B = len(image)
        idx = torch.arange(B, device=image.device)
        ti, ij = idx.repeat_interleave(B), idx.repeat(B)                      # pair k = (k // B, k % B)
        kv = self.prepare_gallery(image_tokens)

        if self.training and self.checkpoint_pairs:
            p = torch.cat([checkpoint(lambda a, b: self.pseudo_feats(text[3][a], kv, b), ti[s:s + self.checkpoint_pairs],
                                      ij[s:s + self.checkpoint_pairs], use_reentrant=False)
                           for s in range(0, B * B, self.checkpoint_pairs)])
        else:
            p = self.pseudo_feats(text[3][ti], kv, ij)
        p0 = self.pseudo_feats(self.generator.null(B), kv, idx)                # image-only pseudo caption, [B, D]

        t = text[2]
        ht = F.normalize(self.head(t).float(), dim=-1)
        sim = ht @ F.normalize(self.head(p0).float(), dim=-1).t()              # query-free ranking, a diagnostic
        score = (ht[ti] * F.normalize(self.head(p).float(), dim=-1)).sum(-1).view(B, B)
        return {'sim': score, 'null_sim': sim,
                'pseudo_feat': p.view(B, B, -1),                              # [i, j]: image j written for query i
                'null_feat': p0, 'text_feat': t,
                'image_feat': p0,                                              # ID loss sees the image-only text, never the query
                'image_logits': self.classifier(p0), 'text_logits': self.classifier(t)}
