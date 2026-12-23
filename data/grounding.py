"""Grounding-aware data for the slot-retrieval model (plain module, not nbdev-generated).

Grounding files (datasets/T2I-VeRW, see GROUNDING.md there):
  grounding_annotations.jsonl       one line per image: its own caption's phrases grounded on itself
      {image, id, split, caption, groundings: [{part, text, object, count, part_boxes, boxes}]}
  grounding_cross_shard*of*.jsonl   train only: a caption's phrases grounded on the OTHER images of its id
      {caption_image, image, id, groundings: [same list, same order as the caption's own groundings]}
  Boxes are [[x0, y0, x1, y1], score] in original-image pixels.

Labels for a (phrase j of image c's caption, image n of the same id):
  n == c  -> visible, boxes = own boxes (the caption was written for this image)
  n != c  -> best value-box score < absent_below: absent; >= visible_from: visible (boxes = its boxes);
             in between: unknown (left out of every loss; masked in the phrase loss)
Captions are keyed by (image, caption_idx); files without caption_idx (T2I-VeRW, one caption per image) use 0.
Phrase spans are token positions in the CLIP-tokenised caption (exact token match, else best fuzzy window);
phrases cut off by CLIP's 77-token limit, or not found, are dropped.
"""

import glob
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from clip.simple_tokenizer import SimpleTokenizer
from PIL import Image
from torch.utils.data import Dataset, Sampler

from .dataset import CLIP_MEAN, CLIP_STD

__all__ = ['GroundingIndex', 'SlotTrainDataset', 'SlotTestQueries', 'PKBatchSampler', 'RandomBatchSampler', 'collate_slot_batch']

MAX_BOXES = 4                                     # boxes kept per (phrase, image) pair (counts above 4 are rare)
_tok = SimpleTokenizer()
SOT, EOT, CTX = _tok.encoder['<|startoftext|>'], _tok.encoder['<|endoftext|>'], 77


def tokenize(caption):
    """clip.tokenize(caption, truncate=True) as a list: [SOT] + first 75 BPE tokens + [EOT]."""
    ids = _tok.encode(caption)[:CTX - 2]
    return [SOT] + ids + [EOT]


def find_span(cap_ids, phrase, min_overlap=0.5):
    """(start, end) token positions (end exclusive) of `phrase` inside the tokenised caption, or None.
    Exact token subsequence first; otherwise the window (phrase length .. +4 tokens) holding the largest share of the
    phrase's tokens, if that share >= min_overlap (handles phrases the LLM lightly reworded)."""
    ph = _tok.encode(phrase)
    if not ph:
        return None
    body = cap_ids[1:-1]                          # positions 1..len-2 in cap_ids
    n = len(ph)
    for s in range(len(body) - n + 1):
        if body[s:s + n] == ph:
            return s + 1, s + 1 + n
    best, best_span, want = 0.0, None, set(ph)
    for L in range(n, n + 5):
        for s in range(0, max(0, len(body) - L) + 1):
            win = body[s:s + L]
            if not win:
                continue
            share = len(want & set(win)) / len(want)
            if share > best + 1e-9:
                best, best_span = share, (s + 1, s + 1 + len(win))
    return best_span if best >= min_overlap else None


def best_score(g):
    return max((s for _, s in g['boxes']), default=0.0)


class GroundingIndex:
    """Phrases with spans per image, and (phrase, same-id image) visibility labels + boxes."""

    def __init__(self, root, own_file='grounding_annotations.jsonl', cross_glob='grounding_cross_shard*of*.jsonl',
                 absent_below=None, visible_from=None, load_cross=True, absent_parts=None, skip_parts=(),
                 drop_flat_boxes=False):
        """absent_parts: parts whose low cross-image scores count as absent (None = all); other parts' are unknown.
        skip_parts: parts whose phrases are not used at all (CUHK-PEDES: 'pose', which has no boxes).
        drop_flat_boxes: ignore zero-area boxes (a pair left without boxes is not supervised)."""
        self.absent_parts = None if absent_parts is None else set(absent_parts)
        self.drop_flat, skip_parts = drop_flat_boxes, set(skip_parts or ())
        root = Path(root)
        self.own, self.phrases, self.stats = {}, {}, defaultdict(int)
        for line in open(root / own_file):
            r = json.loads(line)
            key = (r['image'], r.get('caption_idx', 0))
            self.own[key] = r
            ids = tokenize(r['caption'])
            ph = []
            for d, g in enumerate(r['groundings']):
                if g['part'] in skip_parts:
                    self.stats['skipped_parts'] += 1
                    continue
                span = find_span(ids, g['text'])
                self.stats['phrases'] += 1
                if span is None:
                    self.stats['dropped_no_span'] += 1
                    continue
                ph.append({'detail': d, 'span': span, 'text': g['text'], 'boxes': self._boxes(g)})
            self.phrases[key] = ph
        self.absent_below, self.visible_from = absent_below, visible_from
        self.cross = {}
        if load_cross:
            files = sorted(glob.glob(str(root / cross_glob)))
            for f in files:
                for line in open(f):
                    r = json.loads(line)
                    self.cross[(r['caption_image'], r.get('caption_idx', 0), r['image'])] = r['groundings']
            self.stats['cross_pairs'] = len(self.cross)

    def _boxes(self, g):
        return [b for b, _ in g['boxes'] if not self.drop_flat or (b[2] > b[0] and b[3] > b[1])]

    def label(self, cap_key, detail, image):
        """(visible, boxes) for detail `detail` of caption cap_key = (image, caption_idx) on `image`; None when unknown."""
        if image == cap_key[0]:
            return 1, self._boxes(self.own[cap_key]['groundings'][detail])
        G = self.cross.get((*cap_key, image))
        if G is None or self.absent_below is None:
            return None
        sc = best_score(G[detail])
        if sc < self.absent_below:
            return (0, []) if self.absent_parts is None or G[detail]['part'] in self.absent_parts else None
        if sc >= self.visible_from:
            return 1, self._boxes(G[detail])
        return None


class SlotTrainDataset(Dataset):
    """Train images (those with parsed captions) -> image (augmented), caption tokens, pid, and the affine map from
    original-pixel boxes to normalised [0, 1] coordinates of the augmented image."""

    def __init__(self, samples, index, image_size=(224, 224), pad_crop=10, random_erasing=0.5, hflip=0.0):
        # samples: [(label, path, caption, (image key, caption_idx))], restricted to captions with grounding
        self.samples, self.index = samples, index
        self.size, self.pad, self.hflip = tuple(image_size), pad_crop, hflip
        self.norm = T.Normalize(CLIP_MEAN, CLIP_STD)
        self.erase = T.RandomErasing(p=random_erasing, scale=(0.02, 0.4), value=0) if random_erasing else None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        pid, path, caption, key = self.samples[i]
        img = Image.open(path).convert('RGB')
        W0, H0 = img.size
        h, w = self.size
        x = TF.to_tensor(TF.resize(img, [h, w], interpolation=T.InterpolationMode.BICUBIC))
        flip = bool(self.hflip) and random.random() < self.hflip
        if flip:
            x = x.flip(-1)
        dx = dy = 0
        if self.pad:
            x = TF.pad(x, [self.pad] * 4)
            dy, dx = random.randint(0, 2 * self.pad), random.randint(0, 2 * self.pad)
            x = x[:, dy:dy + h, dx:dx + w]
        x = self.norm(x)
        if self.erase is not None:
            x = self.erase(x)
        # original pixel x -> normalised: (x * w / W0 + pad - dx) / w; flipped: x * w / W0 becomes w - x * w / W0
        aff = torch.tensor([w / W0 / w, h / H0 / h, (self.pad - dx) / w, (self.pad - dy) / h])
        if flip:
            aff[0], aff[2] = -aff[0], 1 + aff[2]
        return {'pid': pid, 'image': x, 'caption': torch.tensor(tokenize(caption) + [0] * (CTX - len(tokenize(caption)))),
                'key': key, 'aff': aff}


def _norm_boxes(boxes, aff):
    sx, sy, ox, oy = aff.tolist()
    out = []
    for x0, y0, x1, y1 in boxes[:MAX_BOXES]:
        xa, xb = x0 * sx + ox, x1 * sx + ox
        out.append([min(xa, xb), y0 * sy + oy, max(xa, xb), y1 * sy + oy])             # min/max: sx < 0 when flipped
    return out


def collate_slot_batch(items, index):
    """Stack images/captions and build the phrase list and the same-id (phrase, image) label pairs of this batch.

    phrase_cap [J]      batch index of the caption the phrase comes from
    phrase_span [J, 2]  token positions (end exclusive)
    pair_j, pair_n [P]  labelled (phrase, batch image) pairs, same id only; unknown pairs are left out
    pair_vis [P]        1 visible / 0 absent
    pair_boxes [P, 4, 4], pair_box_mask [P, 4]   normalised xyxy boxes of visible pairs
    """
    batch = {'pid': torch.tensor([it['pid'] for it in items]),
             'image': torch.stack([it['image'] for it in items]),
             'caption': torch.stack([it['caption'] for it in items])}
    keys = [it['key'] for it in items]
    pcap, pspan, pj, pn, pvis, pbox, pmask = [], [], [], [], [], [], []
    for b, key in enumerate(keys):
        for ph in index.phrases.get(key, []):
            j = len(pcap)
            pcap.append(b), pspan.append(ph['span'])
            for n, ((image_n, _), it_n) in enumerate(zip(keys, items)):
                if it_n['pid'] != items[b]['pid']:
                    continue
                lab = index.label(key, ph['detail'], image_n)
                if lab is None:
                    continue
                vis, boxes = lab
                nb = _norm_boxes(boxes, it_n['aff']) if vis else []
                if vis and not nb:
                    continue                                    # visible but no box: can't supervise, leave unknown
                pj.append(j), pn.append(n), pvis.append(vis)
                pbox.append(nb + [[0, 0, 0, 0]] * (MAX_BOXES - len(nb)))
                pmask.append([1] * len(nb) + [0] * (MAX_BOXES - len(nb)))
    batch.update(phrase_cap=torch.tensor(pcap, dtype=torch.long),
                 phrase_span=torch.tensor(pspan, dtype=torch.long).view(-1, 2),
                 pair_j=torch.tensor(pj, dtype=torch.long), pair_n=torch.tensor(pn, dtype=torch.long),
                 pair_vis=torch.tensor(pvis, dtype=torch.float),
                 pair_boxes=torch.tensor(pbox, dtype=torch.float).view(-1, MAX_BOXES, 4),
                 pair_box_mask=torch.tensor(pmask, dtype=torch.bool).view(-1, MAX_BOXES))
    return batch


class PKBatchSampler(Sampler):
    """P identities x K images per global batch (TransReID's RandomIdentitySampler), split across DDP ranks so that
    every identity's K images land on the same rank (all same-id labels are then local to a rank).

    Each epoch: every id's images are shuffled (ids with fewer than K images are padded by repetition) and cut into
    chunks of K; chunks are shuffled and grouped P at a time (one id per chunk in a batch). Rank r takes chunks
    [r * P/world, (r+1) * P/world) of every batch."""

    def __init__(self, pids, P, K, rank=0, world=1, seed=1):
        assert P % world == 0, f'P={P} must be divisible by the world size {world}'
        self.by_pid = defaultdict(list)
        for i, pid in enumerate(pids):
            self.by_pid[pid].append(i)
        self.P, self.K, self.rank, self.world, self.seed, self.epoch = P, K, rank, world, seed, 0
        self._len = len(self._batches())

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _batches(self):
        rng = random.Random(self.seed * 100003 + self.epoch)
        chunks = defaultdict(list)
        for pid, idx in self.by_pid.items():
            idx = list(idx)
            if len(idx) < self.K:
                idx = idx + [rng.choice(idx) for _ in range(self.K - len(idx))]
            rng.shuffle(idx)
            for s in range(0, len(idx) - self.K + 1, self.K):
                chunks[pid].append(idx[s:s + self.K])
        batches, avail = [], [p for p in chunks if chunks[p]]
        while len(avail) >= self.P:
            sel = rng.sample(avail, self.P)
            batches.append([chunks[p].pop(0) for p in sel])
            avail = [p for p in avail if chunks[p]]
        return batches

    def __iter__(self):
        per = self.P // self.world
        for b in self._batches():
            yield [i for c in b[self.rank * per:(self.rank + 1) * per] for i in c]

    def __len__(self):
        return self._len


class RandomBatchSampler(Sampler):
    """Plain shuffled batches of `batch` samples (last partial batch dropped), split across DDP ranks."""

    def __init__(self, n, batch, rank=0, world=1, seed=1):
        assert batch % world == 0
        self.n, self.batch, self.rank, self.world, self.seed, self.epoch = n, batch, rank, world, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        idx = list(range(self.n))
        random.Random(self.seed * 100003 + self.epoch).shuffle(idx)
        per = self.batch // self.world
        for b in range(len(self)):
            yield idx[b * self.batch + self.rank * per: b * self.batch + (self.rank + 1) * per]

    def __len__(self):
        return self.n // self.batch


class SlotTestQueries(Dataset):
    """Test queries with their phrase spans (phrases from the grounding file; captions without one get none)."""

    def __init__(self, records, index):
        # records: [(pid, caption, (image key, caption_idx))]
        self.records, self.index = records, index

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        pid, caption, key = self.records[i]
        ids = tokenize(caption)
        spans = [ph['span'] for ph in self.index.phrases.get(key, [])]
        return {'pid': pid, 'caption': torch.tensor(ids + [0] * (CTX - len(ids))), 'spans': spans}


def collate_queries(items):
    pcap, pspan = [], []
    for b, it in enumerate(items):
        for s in it['spans']:
            pcap.append(b), pspan.append(s)
    return {'pid': torch.tensor([it['pid'] for it in items]), 'caption': torch.stack([it['caption'] for it in items]),
            'phrase_cap': torch.tensor(pcap, dtype=torch.long), 'phrase_span': torch.tensor(pspan, dtype=torch.long).view(-1, 2)}
