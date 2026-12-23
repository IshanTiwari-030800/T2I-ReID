"""Visibility-aware deformable slot retrieval on T2I-VeRW or CUHK-PEDES, single GPU or DDP (torchrun), logging to Weights & Biases.

    torchrun --nproc_per_node 2 train_slots.py --config configs/slot_retrieval.yaml [key=value ...]

Reuses train.py's config loading, optimiser schedule, checkpointing and metrics. Gallery features (g, slots s_k,
visibility v_k) never see text; they are cached in fp16 at evaluation. Retrieval: stage 1 ranks the gallery by
cos(t, g); stage 2 re-ranks the top N with S = cos(t, g) + lambda * S_phrase.
"""

import gc
import json
import math
import os
import random
import time
from collections import defaultdict
from contextlib import nullcontext
from functools import partial

import clip
import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_fn
import torch.nn.functional as F
import wandb
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from t2i_reid.train import load_config, set_seed, setup_logger, build_scheduler, save_checkpoint, wandb_log, logger, CKPT_NAME
from t2i_reid.data import T2IReIDDataset, ImageDataset, build_transform
from t2i_reid.data.grounding import (GroundingIndex, SlotTrainDataset, SlotTestQueries, PKBatchSampler,
                                     RandomBatchSampler, collate_slot_batch, collate_queries)
from t2i_reid.loss import id_loss
from t2i_reid.loss.slot_losses import sdm_rect, partial_positive_phrase_loss, box_losses, visibility_loss
from t2i_reid.model.slot_retrieval import SlotRetrieval, phrase_scores, aggregate_phrase_scores
from t2i_reid.utils import t2i_metrics


# ----------------------------------------------------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------------------------------------------------

def setup_dist(use_cuda):
    if 'WORLD_SIZE' not in os.environ:
        return 0, 1, 0
    dist.init_process_group('nccl' if use_cuda else 'gloo')
    rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ['LOCAL_RANK'])
    if use_cuda:
        torch.cuda.set_device(local)
    return rank, world, local


def load_clip(cfg, device):

    """CLIP ViT-B/16 (default) or a checkpoint given by model.clip_ckpt (e.g. a patch-8 CLIP); the positional
    embedding is bicubically resized when the checkpoint's grid differs from image_size / patch."""

    path = cfg.model.get('clip_ckpt') or 'ViT-B/16'
    model, _ = clip.load(path, device='cpu', jit=False)
    v = model.visual
    patch = v.conv1.kernel_size[0]
    rows, cols = (s // patch for s in cfg.data.image_size)
    pe = v.positional_embedding.data
    old = int(math.sqrt(pe.shape[0] - 1))

    if (old, old) != (rows, cols):
        cls, pos = pe[:1], pe[1:].reshape(1, old, old, -1).permute(0, 3, 1, 2)
        pos = F.interpolate(pos.float(), size=(rows, cols), mode='bicubic', align_corners=False)
        v.positional_embedding = torch.nn.Parameter(torch.cat([cls, pos.permute(0, 2, 3, 1).reshape(rows * cols, -1).to(pe.dtype)]))
        logger.info(f'Resized CLIP positional embedding {old}x{old} -> {rows}x{cols}')
    return model.to(device)


def build_optimizer(cfg, model):

    """AdamW: CLIP backbone at optim.lr, new modules at optim.head_lr, and the deformable sampling offsets and
    reference-point parameters at head_lr * optim.offset_lr_mult (Deformable DETR uses 0.1). No weight decay on
    1-D params."""

    if cfg.optim.get('recipe') == 'irra':
        return build_irra_optimizer(cfg, model)
    groups = defaultdict(list)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith('clip.'):
            key = 'backbone'
        elif 'sampling_offsets' in name or 'ref_heads' in name or 'ref_logit' in name:
            key = 'offsets'
        else:
            key = 'head'
        groups[(key, 'no_decay' if p.ndim <= 1 else 'decay')].append(p)

    lrs = {'backbone': cfg.optim.lr, 'head': cfg.optim.head_lr, 'offsets': cfg.optim.head_lr * cfg.optim.offset_lr_mult}
    pg = [{'params': ps, 'name': f'{k}/{d}', 'lr': lrs[k], 'weight_decay': cfg.optim.weight_decay if d == 'decay' else 0.0}
          for (k, d), ps in sorted(groups.items())]

    return torch.optim.AdamW(pg, betas=tuple(cfg.optim.betas))


def build_irra_optimizer(cfg, model):

    """IRRA's optimiser (solver/build.py of anosorae/IRRA): Adam with L2 weight decay and eps 1e-3; biases at
    lr * bias_lr_mult without weight decay; new modules (here everything outside CLIP) at head_lr, biases included."""

    groups = defaultdict(list)
    for name, p in model.named_parameters():
        if p.requires_grad:
            groups[('backbone' if name.startswith('clip.') else 'head', 'bias' in name)].append(p)
    O = cfg.optim
    lrs = {('backbone', False): O.lr, ('backbone', True): O.lr * O.bias_lr_mult, ('head', False): O.head_lr, ('head', True): O.head_lr}
    pg = [{'params': ps, 'name': k + ('_bias' if b else ''), 'lr': lrs[(k, b)], 'weight_decay': 0.0 if b else O.weight_decay}
          for (k, b), ps in sorted(groups.items())]
    return torch.optim.Adam(pg, betas=tuple(O.betas), eps=O.eps)


def gather(x, world):
    """all_gather with gradients (backward sums the gradients of every rank's copy into the owner's slice)."""
    return x if world == 1 else torch.cat(dist_fn.all_gather(x.contiguous()), 0)


def gather_nograd(x, world):
    if world == 1:
        return x
    out = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(out, x.contiguous())
    return torch.cat(out, 0)


# ----------------------------------------------------------------------------------------------------------------
# Training step
# ----------------------------------------------------------------------------------------------------------------

def train_step(cfg, model, batch, device, autocast, rank, world):
    L = cfg.loss
    image, caption, pid = (batch[k].to(device, non_blocking=True) for k in ('image', 'caption', 'pid'))
    pcap, pspan = batch['phrase_cap'].to(device), batch['phrase_span'].to(device)
    pj, pn, pvis = batch['pair_j'].to(device), batch['pair_n'].to(device), batch['pair_vis'].to(device)
    pboxes, pbmask = batch['pair_boxes'].to(device), batch['pair_box_mask'].to(device)

    with autocast():
        out = model(image, caption, pcap, pspan)

    B = len(pid)
    g_l, t_l = F.normalize(out['g'].float(), dim=-1), F.normalize(out['t'].float(), dim=-1)
    g_all, t_all = gather(g_l, world), gather(t_l, world)
    s_all, v_all = gather(out['s'], world), gather(out['v'], world)
    pid_all = gather_nograd(pid, world)

    # 1) global retrieval: SDM both directions over the global batch + ID loss
    l_sdm = sdm_rect(t_l @ g_all.t(), pid, pid_all, L.temperature) + sdm_rect(g_l @ t_all.t(), pid, pid_all, L.temperature)
    l_id = id_loss(out['image_logits'], out['text_logits'], pid)

    # phrase -> slot scoring against every gathered image
    a, dot, w, score = phrase_scores(out['p'], s_all, v_all, L.tau_a)            # [J, N(, K)]
    gn = rank * B + pn                                                            # pair image index in the gathered batch

    # 2) partial-positive phrase contrastive: positives = same-id images where the phrase is visible
    pos = torch.zeros_like(score, dtype=torch.bool)
    vis_pairs = pvis > 0.5
    pos[pj[vis_pairs], gn[vis_pairs]] = True
    l_phrase = partial_positive_phrase_loss(score, pid[pcap], pid_all, pos, L.phrase_temperature)

    # 3) box localisation on visible pairs (last layer, or every layer with deep supervision)
    zero = score.sum() * 0
    l_box = l_ref = frac = zero
    if vis_pairs.any():
        vj, vn, vgn = pj[vis_pairs], pn[vis_pairs], gn[vis_pairs]
        a_pair = a[vj, vgn].detach()                                              # [P, K]
        layers = range(len(out['locations'])) if L.deep_supervision else [len(out['locations']) - 1]
        for li in layers:
            lb, lr_, fr = box_losses(a_pair, out['locations'][li][vn], out['weights'][li][vn], out['refs'][li][vn],
                                     pboxes[vis_pairs], pbmask[vis_pairs], L.box_tau)
            l_box, l_ref, frac = l_box + lb / len(layers), l_ref + lr_ / len(layers), fr
    # 4) visibility BCE on every labelled same-id pair (own image: visible; others: from the cross-image grounding)
    l_vis = visibility_loss(w[pj, gn], pvis) if len(pj) else zero

    loss = (L.sdm_weight * l_sdm + L.id_weight * l_id + L.phrase_weight * l_phrase + L.box_weight * l_box
            + L.ref_weight * l_ref + L.vis_weight * l_vis)

    with torch.no_grad():
        sim = t_l @ g_all.t()
        wl = w[pj, gn]
        stats = {'loss': loss.item(), 'loss_sdm': l_sdm.item(), 'loss_id': l_id.item(), 'loss_phrase': l_phrase.item(),
                 'loss_box': float(l_box), 'loss_ref': float(l_ref), 'loss_vis': float(l_vis),
                 'batch_t2i_r1': (pid_all[sim.argmax(1)] == pid).float().mean().item(),
                 'box_mass_inside': float(frac),
                 'v_mean': out['v'].mean().item(),
                 'w_visible': wl[pvis > 0.5].mean().item() if (pvis > 0.5).any() else float('nan'),
                 'w_absent': wl[pvis < 0.5].mean().item() if (pvis < 0.5).any() else float('nan'),
                 'absent_frac': (pvis < 0.5).float().mean().item() if len(pvis) else 0.0,
                 'assign_entropy': -(a * a.clamp_min(1e-9).log()).sum(-1).mean().item() if len(a) else 0.0,
                 'phrases': float(len(pcap)), 'pairs': float(len(pj))}
    return loss, stats


# ----------------------------------------------------------------------------------------------------------------
# Evaluation (rank 0)
# ----------------------------------------------------------------------------------------------------------------

def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate(model, query_loader, gallery_loader, device, autocast, cfg, dump_path=None):
    """Stage 1 (global cosine) -> top-N -> stage 2 (S = cos + lambda * S_phrase), from an fp16 gallery cache.
    Also reports S over all pairs (no stage-1 cut) and latency / memory numbers."""
    model.eval()
    E, lam, N = cfg.eval, cfg.loss.lam, cfg.eval.top_n
    # --- gallery cache ---
    sync(device); t0 = time.time()
    G, S, V, gp, dump = [], [], [], [], None
    with autocast():
        for batch in gallery_loader:
            o = model.encode_image_full(batch['image'].to(device, non_blocking=True))
            G.append(F.normalize(o['g'].float(), dim=-1).half()), S.append(o['s'].half()), V.append(o['v'].half())
            gp.append(batch['pid'])
            if dump is None and dump_path:
                dump = {k: [x[:64].float().cpu() for x in o[k]] for k in ('locations', 'weights', 'refs')}
    sync(device); t_gallery = time.time() - t0
    G, S, V, gp = torch.cat(G), torch.cat(S), torch.cat(V), torch.cat(gp).to(device)
    if dump_path:
        torch.save(dump, dump_path)

    # --- queries ---
    sync(device); t0 = time.time()
    T, P, PC, qp, off = [], [], [], [], 0
    with autocast():
        for batch in query_loader:
            t, p = model.encode_text_full(batch['caption'].to(device), batch['phrase_cap'].to(device),
                                          batch['phrase_span'].to(device))
            T.append(F.normalize(t.float(), dim=-1)), P.append(p.float()), PC.append(batch['phrase_cap'].to(device) + off)
            qp.append(batch['pid']); off += len(batch['pid'])
    sync(device); t_text = time.time() - t0
    T, P, PC, qp = torch.cat(T), torch.cat(P), torch.cat(PC), torch.cat(qp).to(device)
    Q = len(qp)

    # stage 1
    sync(device); t0 = time.time()
    sim_g = T @ G.float().t()                                                     # [Q, G]
    top = sim_g.topk(min(N, sim_g.shape[1]), dim=1).indices                       # [Q, N]
    sync(device); t_stage1 = time.time() - t0

    # stage 2 on the top N only: J x K dot products per candidate
    sync(device); t0 = time.time()
    s_phrase_top = torch.zeros(Q, top.shape[1], device=device)
    chunk = 256
    for q0 in range(0, Q, chunk):
        q1 = min(Q, q0 + chunk)
        sel = (PC >= q0) & (PC < q1)
        if not sel.any():
            continue
        pc = PC[sel] - q0
        s_c, v_c = S[top[q0:q1]].float(), V[top[q0:q1]].float()                     # [Qc, N, K, D], [Qc, N, K]
        dot = torch.einsum('jd,jnkd->jnk', P[sel], s_c[pc])
        a = (dot / cfg.loss.tau_a).softmax(-1)
        av = a * v_c[pc]
        w = av.sum(-1)
        sc = (av * dot).sum(-1) / (w + 1e-6)
        s_phrase_top[q0:q1] = aggregate_phrase_scores(w, sc, pc, q1 - q0)
    rerank = sim_g.clone()
    rerank.scatter_(1, top, 10 + sim_g.gather(1, top) + lam * s_phrase_top)    # top N first, in S order
    sync(device); t_stage2 = time.time() - t0

    # S over every pair (diagnostic: what re-ranking the whole gallery would give)
    s_full = torch.zeros(Q, len(gp), device=device)
    for q0 in range(0, Q, 64):
        q1 = min(Q, q0 + 64)
        sel = (PC >= q0) & (PC < q1)
        if sel.any():
            _, _, w, sc = phrase_scores(P[sel], S.float(), V.float(), cfg.loss.tau_a)
            s_full[q0:q1] = aggregate_phrase_scores(w, sc, PC[sel] - q0, q1 - q0)

    m = t2i_metrics(rerank, qp, gp)
    for lam_x in E.get('lam_sweep') or []:                                        # lambda is eval-only: free to sweep
        rr = sim_g.clone()
        rr.scatter_(1, top, 10 + sim_g.gather(1, top) + lam_x * s_phrase_top)
        m.update({f'lam{lam_x:g}/{k}': v for k, v in t2i_metrics(rr, qp, gp).items() if k in ('R1', 'R5', 'R10', 'mAP', 'mINP')})

    m.update({f'global_{k}': v for k, v in t2i_metrics(sim_g, qp, gp).items()})
    m.update({f'full_{k}': v for k, v in t2i_metrics(sim_g + lam * s_full, qp, gp).items()})

    K, D = S.shape[1], S.shape[2]

    m.update({'time/gallery_ms_per_image': 1000 * t_gallery / len(gp),
              'time/query_ms_text_encode': 1000 * t_text / Q,
              'time/query_ms_stage1': 1000 * t_stage1 / Q,
              'time/query_ms_stage2': 1000 * t_stage2 / Q,
              'mem/bytes_per_gallery_image': (D + K * D + K) * 2,
              'mem/bytes_per_gallery_image_dual': D * 2})

    model.train()

    return m

# ----------------------------------------------------------------------------------------------------------------

def load_records(cfg):
    """Annotation records with 'key' = file_path without data.image_prefix, i.e. the name the grounding files use."""
    recs = json.load(open(os.path.join(cfg.data.root, cfg.data.ann_file)))
    return [{**r, 'key': r['file_path'].removeprefix(cfg.data.get('image_prefix') or '')} for r in recs]


def test_records(cfg, holdout=None, split=None):
    """(pid, caption, (image key, caption_idx)) for every evaluation query: the test split, or the held-out train ids."""
    split = split or cfg.data.test_split
    keep = (lambda r: r['split'] == 'train' and r['id'] in holdout) if holdout is not None else (lambda r: r['split'] == split)
    return [(r['id'], c, (r['key'], i)) for r in load_records(cfg) if keep(r) for i, c in enumerate(r['captions'])]


def holdout_ids(cfg):
    """Train vehicle ids held out as a validation set (data.holdout_frac of them, fixed by data.holdout_seed), or None."""
    frac = cfg.data.get('holdout_frac') or 0
    if not frac:
        return None
    recs = json.load(open(os.path.join(cfg.data.root, cfg.data.ann_file)))
    ids = sorted({r['id'] for r in recs if r['split'] == 'train'})
    return set(random.Random(cfg.data.get('holdout_seed', 0)).sample(ids, round(frac * len(ids))))


def main():
    cfg, _ = load_config()
    use_cuda = cfg.device == 'cuda'
    rank, world, local = setup_dist(use_cuda)
    main_proc = rank == 0
    device = torch.device('cuda', local) if use_cuda else torch.device('cpu')
    os.makedirs(cfg.output_dir, exist_ok=True)
    save_weights, save_resume = cfg.get('save', {}).get('weights', True), cfg.get('save', {}).get('resume', True)
    ckpt_path = os.path.join(cfg.output_dir, CKPT_NAME)
    resuming = cfg.resume and os.path.exists(ckpt_path)
    if main_proc:
        setup_logger(cfg.output_dir, resuming)
        logger.info('Config:\n' + OmegaConf.to_yaml(cfg))
    set_seed(cfg.seed + rank)
    use_amp = cfg.optim.amp == 'bf16' and device.type == 'cuda'
    autocast = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if use_amp else nullcontext

    # --- data ---
    dataset = T2IReIDDataset(root=cfg.data.root, ann_file=cfg.data.ann_file, test_split=cfg.data.test_split)
    gcfg = cfg.grounding
    use_gr = gcfg.get('use', True)                          # False: no phrases at all -> only SDM + ID train, ranking = cos(t, g)
    index = GroundingIndex(cfg.data.root, gcfg.own_file, gcfg.cross_glob, gcfg.absent_below, gcfg.visible_from,
                           load_cross=use_gr and gcfg.absent_below is not None, absent_parts=gcfg.get('absent_parts'),
                           skip_parts=gcfg.get('skip_parts'), drop_flat_boxes=gcfg.get('drop_flat_boxes', False))
    if not use_gr:
        index.phrases.clear()
    records = load_records(cfg)
    cap_keys = [(r['key'], i) for r in records if r['split'] == 'train' for i in range(len(r['captions']))]  # dataset.train order
    assert len(cap_keys) == len(dataset.train)
    train_samples = [(*s, k) for s, k in zip(dataset.train, cap_keys) if k in index.own or not use_gr]    # drops captions Qwen couldn't parse
    held = holdout_ids(cfg)
    if held is not None:                                                            # validation = held-out train ids
        recs = {r['key']: r['id'] for r in records}
        train_samples = [s for s in train_samples if recs[s[3][0]] not in held]
        eval_gallery = [(r['id'], str(dataset.root / r['file_path'])) for r in records if r['id'] in held]
    else:
        eval_gallery = dataset.gallery
    if main_proc:
        logger.info(repr(dataset))
        if held is not None:
            logger.info(f'Validation on {len(held)} held-out train ids: {len(eval_gallery)} gallery images, '
                        f'{len(test_records(cfg, held))} queries; training on {len(train_samples)} captions')
        logger.info(f'Grounding: {dict(index.stats)}; train captions with grounding {len(train_samples)} '
                    f'(dropped {len(dataset.train) - len(train_samples)})')
    if cfg.data.get('sampler', 'pk') == 'random':
        sampler = RandomBatchSampler(len(train_samples), cfg.data.P * cfg.data.K, rank, world, cfg.seed)
    else:
        sampler = PKBatchSampler([s[0] for s in train_samples], cfg.data.P, cfg.data.K, rank, world, cfg.seed)
    gc.collect(), gc.freeze()                                                       # keeps forked workers from copying the grounding index
    common = dict(num_workers=cfg.data.num_workers, pin_memory=True, persistent_workers=cfg.data.num_workers > 0)
    train_loader = DataLoader(SlotTrainDataset(train_samples, index, cfg.data.image_size, cfg.data.aug.pad_crop,
                                               cfg.data.aug.random_erasing, cfg.data.aug.get('hflip', 0.0)),
                              batch_sampler=sampler, collate_fn=partial(collate_slot_batch, index=index), **common)
    if main_proc:
        query_loader = DataLoader(SlotTestQueries(test_records(cfg, held), index), batch_size=cfg.data.test_batch_size,
                                  collate_fn=collate_queries, **common)
        gallery_loader = DataLoader(ImageDataset(eval_gallery, build_transform(tuple(cfg.data.image_size))),
                                    batch_size=cfg.data.test_batch_size, **common)
        sel = cfg.data.get('select_split')                       # split that picks the best epoch (null = the evaluation set itself)
        if sel:
            sel_query = DataLoader(SlotTestQueries(test_records(cfg, split=sel), index), batch_size=cfg.data.test_batch_size,
                                   collate_fn=collate_queries, **common)
            sel_gallery = DataLoader(ImageDataset([(r['id'], str(dataset.root / r['file_path'])) for r in records if r['split'] == sel],
                                                  build_transform(tuple(cfg.data.image_size))), batch_size=cfg.data.test_batch_size, **common)
            logger.info(f'Best epoch chosen by mAP on {sel}: {len(sel_gallery.dataset)} images, {len(sel_query.dataset)} queries')
    steps_per_epoch = len(sampler)
    if cfg.log.max_iters_per_epoch:
        steps_per_epoch = min(steps_per_epoch, cfg.log.max_iters_per_epoch)
    total_steps = cfg.optim.epochs * steps_per_epoch

    # --- model ---
    m = cfg.model
    model = SlotRetrieval(load_clip(cfg, device), dataset.num_train_pids, m.embed_dim, m.num_slots, m.num_layers,
                          m.num_heads, m.num_points, m.multi_scale, m.mid_layer, m.dropout).to(device)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer, total_steps, steps_per_epoch)
    params = [p for p in model.parameters() if p.requires_grad]
    if main_proc:
        logger.info('Param groups: ' + ', '.join(f"{g['name']} ({sum(p.numel() for p in g['params']) / 1e6:.2f}M, lr {g['lr']:.0e})"
                                                 for g in optimizer.param_groups))

    start_epoch, global_step, best, wandb_run_id = 1, 0, {'mAP': -1.0, 'epoch': 0}, None
    if resuming:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model']), optimizer.load_state_dict(ckpt['optimizer']), scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch, global_step, best, wandb_run_id = ckpt['epoch'] + 1, ckpt['global_step'], ckpt['best'], ckpt['wandb_run_id']
        if main_proc:
            logger.info(f"Resumed from {ckpt_path} (finished epoch {ckpt['epoch']}, step {global_step})")
        del ckpt
    raw = model
    if world > 1:
        model = DDP(model, device_ids=[local], find_unused_parameters=True)

    if main_proc and cfg.wandb.enabled and cfg.wandb.mode != 'disabled':
        rc = OmegaConf.to_container(cfg, resolve=True)
        rc.update(world_size=world, steps_per_epoch=steps_per_epoch, total_steps=total_steps,
                  train_captions=len(train_samples), train_images=len({s[1] for s in train_samples}), grounding_stats=dict(index.stats))
        wandb.init(project=cfg.wandb.project, name=cfg.wandb.name or os.path.basename(os.path.normpath(cfg.output_dir)),
                   config=rc, tags=list(cfg.wandb.tags), mode=cfg.wandb.mode, dir=cfg.output_dir, id=wandb_run_id, resume='allow')
        wandb_run_id = wandb.run.id
        ref = cfg.wandb.get('paper') or {'IRRA_mAP': 22.8, 'PFCVR_mAP': 26.2}               # published numbers (default: T2I-VeRW)
        wandb.run.summary.update({f'paper/{k}': v for k, v in ref.items()})

    # --- train ---
    model.train()
    for epoch in range(start_epoch, cfg.optim.epochs + 1):
        sampler.set_epoch(epoch)
        window, w_start, w_steps = defaultdict(float), time.time(), 0
        for it, batch in enumerate(train_loader):
            if it >= steps_per_epoch:
                break
            loss, stats = train_step(cfg, model, batch, device, autocast, rank, world)
            if not math.isfinite(stats['loss']):
                raise FloatingPointError(f'non-finite loss at step {global_step}: {stats}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            stats['grad_norm'] = torch.nn.utils.clip_grad_norm_(params, cfg.optim.grad_clip if cfg.optim.grad_clip is not None else float('inf')).item()
            optimizer.step(), scheduler.step()
            global_step += 1
            for k, v in stats.items():
                if not (isinstance(v, float) and math.isnan(v)):
                    window[k] += v
                    window['n_' + k] += 1
            w_steps += 1
            if main_proc and (global_step % cfg.log.every == 0 or it + 1 == steps_per_epoch):
                el = time.time() - w_start
                avg = {k: window[k] / window['n_' + k] for k in stats if window['n_' + k]}
                lrs = {g['name'].split('/')[0]: g['lr'] for g in optimizer.param_groups}
                sps = w_steps * cfg.data.P * cfg.data.K / el
                logger.info(f'Epoch {epoch} [{it + 1}/{steps_per_epoch}] step {global_step} | loss {avg["loss"]:.4f} '
                            f'(sdm {avg["loss_sdm"]:.3f}, id {avg["loss_id"]:.3f}, phrase {avg["loss_phrase"]:.3f}, '
                            f'box {avg["loss_box"]:.3f}, ref {avg["loss_ref"]:.3f}, vis {avg["loss_vis"]:.3f}) | '
                            f'grad {avg["grad_norm"]:.2f} | r1 {avg["batch_t2i_r1"]:.3f} | inside {avg["box_mass_inside"]:.3f} | '
                            f'w vis/abs {avg.get("w_visible", float("nan")):.3f}/{avg.get("w_absent", float("nan")):.3f} | '
                            f'lr {lrs["backbone"]:.2e} | {sps:.0f} samples/s | mem {torch.cuda.max_memory_allocated() / 2**30 if use_cuda else 0:.1f} GB')
                wandb_log({**{f'train/{k}': v for k, v in avg.items()}, **{f'train/lr_{k}': v for k, v in lrs.items()},
                           'train/samples_per_sec': sps, 'train/gpu_mem_gb': torch.cuda.max_memory_allocated() / 2**30 if use_cuda else 0,
                           'epoch': global_step / steps_per_epoch}, step=global_step)
                window, w_start, w_steps = defaultdict(float), time.time(), 0

        if epoch % cfg.log.eval_every == 0 or epoch == cfg.optim.epochs:
            if main_proc:
                last = epoch == cfg.optim.epochs
                metrics = evaluate(raw, query_loader, gallery_loader, device, autocast, cfg,
                                   dump_path=os.path.join(cfg.output_dir, 'sampling_points_gallery64.pt') if last else None)
                logger.info(f'Eval @ epoch {epoch} (step {global_step}): ' + ' | '.join(f'{k} {v:.2f}' for k, v in metrics.items()))
                wandb_log({**{f'eval/{k}': v for k, v in metrics.items()}, 'epoch': epoch}, step=global_step)
                sel_map = metrics['mAP']
                if sel:
                    sm = evaluate(raw, sel_query, sel_gallery, device, autocast, cfg)
                    sel_map = sm['mAP']
                    logger.info(f'{sel} @ epoch {epoch}: ' + ' | '.join(f'{k} {sm[k]:.2f}' for k in ('R1', 'R5', 'R10', 'mAP', 'mINP', 'global_R1', 'global_mAP')))
                    wandb_log({f'{sel}/{k}': v for k, v in sm.items() if not k.startswith(('time/', 'mem/'))}, step=global_step)
                if sel_map > best.get('select_mAP', best['mAP']):
                    best = {**metrics, 'epoch': epoch, 'select_mAP': sel_map}        # test metrics of the selected epoch
                    if save_weights:
                        torch.save(raw.state_dict(), os.path.join(cfg.output_dir, 'model_best.pth'))
                    logger.info(f"New best {sel or 'eval'} mAP {sel_map:.2f} (eval mAP {metrics['mAP']:.2f}) at epoch {epoch}" + (' -> model_best.pth' if save_weights else ''))
                if wandb.run is not None:
                    wandb.run.summary.update({**{f'best/{k}': v for k, v in best.items()},
                                              **{f'last/{k}': v for k, v in metrics.items()}, 'last/epoch': epoch})
            if world > 1:
                dist.barrier()

        if main_proc and save_resume:
            save_checkpoint(ckpt_path, epoch=epoch, global_step=global_step, best=best, wandb_run_id=wandb_run_id,
                            model=raw.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
        if world > 1:
            dist.barrier()

    if main_proc:
        if save_weights:
            torch.save(raw.state_dict(), os.path.join(cfg.output_dir, 'model_final.pth'))
        logger.info(f"Done. Best mAP {best['mAP']:.2f} at epoch {best['epoch']}")
        if wandb.run is not None:
            wandb.finish()
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
