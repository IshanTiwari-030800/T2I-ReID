# How much does the caption change what the image branch extracts?

This is a measurement of the text-guided deformable models (Experiment 1, Experiment 2, and Experiment 2's no-text
control). It follows one image under two different captions through every stage of the image branch, and measures
how much of the caption's influence survives each stage. Then it checks whether the caption-specific sampling matters
for retrieval at all.

Context (dataset, models, training, all results): `experiments/README.md`. Interactive version of the per-pair
analysis: `experiments/gradcam.ipynb`.

---

## 0. Result in one paragraph

The two captions given to the model are nearly orthogonal (EOT cosine 0.02). In Exp2 they move the sampling points by
~0.5 patch, but the features being sampled are ~85% the same vector everywhere in the image. So each patch query's output changes by only ~10% (Exp1: 3.5%+). Averaging over the 196 queries cuts that to 2.5% (Exp1: 0.4%), and adding it to CLS leaves a 1.6% change in the image vector `g` (Exp1: 0.26%). That remaining change doesn't make `g` agree
better with the caption: the matching score is unchanged at the 5th decimal. At retrieval level, building every
gallery image's `g` from one fixed caption, even an empty one, instead of the query's own caption leaves R1 / mAP
unchanged (Exp2 48.57 / 28.82 vs 48.93 / 28.87; Exp1 47.14 / 26.86 vs 47.03 / 26.85).

---



## 1. What the image branch computes

1. For a pair (caption, image), with d = 512, 196 = 14×14 patch queries, H = 8 heads, P points per head (Exp1: 4,

Exp2 and control: 16):


| Stage    | Computation                                                                                        | Depends on the caption?            |
| -------- | -------------------------------------------------------------------------------------------------- | ---------------------------------- |
| CLIP     | image → `CLS` [d] + 196 patch tokens; caption → tokens [77, d] and `t` (EOT) [d]                   | `t` only                           |
| Offsets  | per query: H×P locations `L` [196, H, P, 2] in [0, 1] and weights `w` [196, H, P] (softmax over P) | **yes** (Exp1, Exp2); no (control) |
| Values   | `v = Linear(patch tokens)` on the 14×14 grid, 8 heads × 64 channels                                | no, the image only                 |
| Sampling | `D[q] = out_proj(Σ_p w · bilinear(v, L))` [196, d]                                                 | through `L`, `w`                   |
| Pooling  | `g = CLS + γ · mean_q D[q]`                                                                        | through `D`                        |
| Score    | `s = cos(t, g)`                                                                                    | through `t` and `g`                |


The caption reaches the score two ways: directly through `t`, and through `g` by changing where (`L`) and how much
(`w`) each query samples. **This analysis measures the second path**, the one the hypothesis is about.

---



## 2. Setup

- **Checkpoints** (best test mAP of each run):
  - Exp1 `logs/exp1_baseline/model_best.pth` (epoch 80)
  - Exp2 `logs/exp2_patch_query/model_best.pth` (epoch 70)
  - control `logs/exp2_control_no_text/model_best.pth` (epoch 70)
- **Pairs:** 64 test images chosen at random (`random.seed(0)`). For each image:
  - caption **A** = the image's own caption
  - caption **B** = a random caption of a **different vehicle**
  - The image is held fixed, so every difference between A and B comes from the caption.
- **Precision:** fp32 inference, no augmentation (224×224 resize).
- **Aggregation:** every number below is a mean over the 64 images (and over queries / heads / points where the
measure is per point), unless it says otherwise.

---



## 3. Measures

Notation: subscripts A and B mean "computed with caption A / B" for the same image.


| Measure             | Definition                                                                                        | Reading                                                                                                                      |
| ------------------- | ------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Caption difference  | `cos(t_A, t_B)`                                                                                   | 1 = same caption; ~0 = unrelated                                                                                             |
| Point shift         | `‖L_A − L_B‖ · 14` per point, in patches; plain mean, mean weighted by `w_A`, and 95th percentile | how far the caption moves a sampling point                                                                                   |
| Top point weight    | `max_p w` per (query, head)                                                                       | 1/P = uniform; 1 = one point per head does all the reading                                                                   |
| Value similarity    | mean cosine between the 196 value tokens of one image (off-diagonal pairs)                        | 1 = every location holds the same feature                                                                                    |
| Shared energy       | `‖mean_q v_q‖² / mean_q ‖v_q‖²`                                                                   | share of value energy in the image-wide mean token; 1 = all tokens identical                                                 |
| Per-query change    | `cos(D_A[q], D_B[q])` and `‖D_A[q] − D_B[q]‖ / ‖D_A[q]‖`                                          | how much one query's output changes with the caption                                                                         |
| Pooled change       | `‖mean D_A − mean D_B‖ / ‖mean D_A‖`                                                              | the change after averaging over queries                                                                                      |
| Coherence           | `‖mean_q (D_A[q] − D_B[q])‖ / mean_q ‖D_A[q] − D_B[q]‖`                                           | 1 = all queries change in the same direction (averaging keeps it); 1/√196 = 0.071 = random directions (averaging cancels it) |
| Branch size         | `‖γ · mean D‖ / ‖CLS‖`                                                                            | how big the deformable part of `g` is next to CLS                                                                            |
| Image vector change | `‖g_A − g_B‖ / ‖g_A‖`                                                                             | the change that reaches the score                                                                                            |
| Score effect        | `cos(t_A, g_A)` vs `cos(t_A, g_B)`                                                                | does `g` built from caption A match caption A better than `g` built from B?                                                  |


---



## 4. Results: the caption's effect at every stage


| Stage                       | Measure                            | Exp1               | Exp2                | Control             |
| --------------------------- | ---------------------------------- | ------------------ | ------------------- | ------------------- |
| **Caption**                 | cos(`t_A`, `t_B`)                  | 0.022              | 0.021               | 0.006               |
| **Sampling points**         | point shift, mean (patches)        | 0.125              | 0.531               | 0                   |
|                             | point shift, weighted by `w_A`     | 0.133              | 0.605               | 0                   |
|                             | point shift, 95th percentile       | 0.453              | 2.094               | 0                   |
|                             | top point weight (uniform = 1/P)   | 0.858 (1/4 = 0.25) | 0.843 (1/16 = 0.06) | 0.760 (1/16 = 0.06) |
| **Sampled features**        | value similarity within an image   | 0.858              | 0.855               | 0.839               |
|                             | shared energy                      | 0.853              | 0.847               | 0.821               |
| **Per-query output** `D[q]` | cos(`D_A[q]`, `D_B[q]`)            | 0.9986             | 0.9914              | 1                   |
|                             | relative change                    | 3.50%              | 10.06%              | 0                   |
| **Mean over 196 queries**   | relative change                    | 0.42%              | 2.49%               | 0                   |
|                             | coherence (random = 0.071)         | 0.136              | 0.238               | —                   |
| **Image vector** `g`        | branch size `‖γ · mean D‖ / ‖CLS‖` | 0.854              | 0.913               | 0.913               |
|                             | relative change                    | 0.263%             | 1.646%              | 0                   |
| **Score**                   | `cos(t_A, g_A)`                    | 0.584752           | 0.593331            | 0.600643            |
|                             | `cos(t_A, g_B)`                    | 0.584724           | 0.593322            | 0.600643            |
|                             | difference                         | 0.000028           | 0.000009            | 0                   |




### Attenuation chain (Exp2)

```
caption A vs B        cos(t_A, t_B) = 0.02          -> the captions are almost unrelated
  sampling points     moved ~0.5-0.6 patch          (95% of points < 2.1 patches)
  per-query D         changed 10%                   <- sampled features are 85% shared, so moving barely matters
  mean over 196       changed 2.5%                  <- query changes only partly aligned (0.24), ~4x cancelled
  g = CLS + γ mean D  changed 1.6%                  <- branch ≈ 0.9 × CLS in size, CLS part fixed
  score cos(t_A, g)   changed 0.000009              <- and the change isn't toward caption A
```

Exp1 follows the same chain, weaker at every stage: 0.13 patch → 3.5% → 0.42% (~8× cancelled) → 0.26% → 0.000028.

---



## 5. Reading each stage

1. **The caption carries a strong signal.** Captions of two different vehicles are nearly orthogonal as CLIP
  text vectors. Whatever goes missing later is lost inside the image branch, not because the captions are similar.
2. **The caption does move the points, a little.** Exp2 moves them ~0.5 patch on average and up to 2 patches at the
  95th percentile. Exp1 moves them only an eighth of a patch. Both models also concentrate each head on one point
   (84–86% of the weight, against 6% or 25% for uniform), so most of the 16 (or 4) points per head contribute
   almost nothing.
3. **Moving the points barely changes what is read.** This is the largest loss. The values are CLIP's
  **last-layer** patch tokens, and after 12 layers of self-attention each token is mostly the image-wide summary:
   85% of each token's energy is the shared mean token, and two tokens anywhere in the image have cosine 0.86.
   Moving a sampling point half a patch, or two patches, mostly reads the same shared vector again. So one query's
   output changes by only 10% (Exp1: 3.5%), even though the captions are unrelated.
4. **Averaging cancels most of what is left.** A caption detail should change a few queries strongly and leave the
  rest alone. Instead every query changes a bit, in directions that only partly agree (coherence 0.24 in Exp2,
   0.14 in Exp1, against 0.07 for random). The mean over 196 queries keeps a quarter (Exp2) or an eighth (Exp1) of
   the per-query change.
5. **The branch is large; its text-dependent part is not.** ‖γ · mean D‖ is 85–91% of ‖CLS‖, so the deformable
  branch is a major part of `g`. The control has the same branch size (0.913) with no caption at all. The branch's
   size comes from what it extracts from the image, not from the caption. The caption changes `g` by 1.6% (Exp2) and
   0.26% (Exp1).
6. **The remaining change is not useful.** If the caption steered the sampling toward evidence for itself, `g`
  built from caption A should score higher against caption A than `g` built from caption B. It doesn't: the
   difference is 0.00001–0.00003 on scores around 0.59. Whatever the caption changes in `g`, it isn't evidence that
   helps match that caption.

---



## 6. Retrieval check: is the query's own caption needed for sampling?

The per-pair measurements above use 64 pairs. This check covers the whole test set.

**Method.**

- Compute every gallery image's offsets, and so its `g`, from **one fixed caption**, the same for all 4,404 gallery
images, instead of from each query's caption.
- Rank the gallery with each query's own `t` as usual: `s = cos(t_query, g_image)`.
- The model then behaves like a dual encoder, so a full evaluation takes ~1 minute instead of ~21.
- If the query-specific geometry mattered, retrieval should drop.


| Model (best checkpoint) | Sampling from                                | R1    | R5    | R10   | R50   | mAP   | mINP |
| ----------------------- | -------------------------------------------- | ----- | ----- | ----- | ----- | ----- | ---- |
| Exp2 (ep 70)            | each query's own caption (normal evaluation) | 48.93 | 74.30 | 83.13 | 95.39 | 28.87 | 8.13 |
|                         | one empty caption `""`                       | 48.57 | 74.32 | 82.99 | 95.46 | 28.82 | 8.14 |
|                         | one random test caption                      | 48.64 | 74.11 | 83.02 | 95.46 | 28.87 | 8.19 |
| Exp1 (ep 80)            | each query's own caption (normal evaluation) | 47.03 | 73.77 | 82.40 | 95.21 | 26.85 | 6.54 |
|                         | one empty caption `""`                       | 47.14 | 73.71 | 82.43 | 95.19 | 26.86 | 6.54 |
|                         | one random test caption                      | 47.12 | 73.68 | 82.45 | 95.19 | 26.86 | 6.54 |


The "normal evaluation" rows are the evaluations logged during training (bf16, same checkpoints).

**No drop.** In Exp2 the largest difference is −0.36 R1 / −0.05 mAP; in Exp1, +0.11 R1 / +0.01 mAP. Sampling every
image the same way, regardless of the query, is as good as sampling it the way each query's caption asks. That is
exactly what the no-text control does, and it matches Exp2 (48.23 / 28.90).

---



## 7. Supporting evidence from training

- **γ ignores the text.** |γ| follows the same curve with and without the caption: Exp2 −0.220 vs control +0.223 at
epoch 70, −0.237 vs +0.241 at epoch 100, within 0.004 at every evaluation. When Exp2's caption starts moving the
points (`offset_text_std` jumps from 0.05 to 0.36 at epoch 30), γ's curve doesn't change. The sign is meaningless:
`out_proj` can absorb it.
- **The training task doesn't need detail.** In-batch text→image R1 reaches ~0.99 by epoch 30–60 and 0.999–1.000
by the end in all three runs. With 80 random vehicles per batch, global appearance ranks the right image first, so
the loss gives no gradient that would reward caption-specific sampling.

---



## 8. One example pair, from the notebook

`experiments/gradcam.ipynb`, query 0 (its own image) as caption A against query 100's caption (different vehicle) as
caption B.


|                                                 | Exp1          | Exp2          | Control       |
| ----------------------------------------------- | ------------- | ------------- | ------------- |
| score `cos(t_A, g_A)`                           | 0.6588        | 0.7597        | 0.7180        |
| CLS-only `cos(t_A, CLS)`                        | 0.4639        | 0.5679        | 0.5563        |
| ‖CLS‖ / ‖γ · mean D‖                            | 15.39 / 12.46 | 14.45 / 13.46 | 14.57 / 12.59 |
| point shift, weighted mean / max (patches)      | 0.26 / 0.86   | 0.25 / 4.10   | 0 / 0         |
| cos(`g_A`, `g_B`)                               | 0.999998      | 0.99998       | 1             |
| cos(branch_A, branch_B)                         | 0.999995      | 0.99997       | 1             |
| word saliency via `t` (total)                   | 0.670         | 0.418         | 0.607         |
| word saliency via the sampling geometry (total) | 0.00062       | 0.0013        | 0             |


**Word saliency** is |gradient × input| at the caption's token embeddings, summed over tokens:

- via `t`: target `cos(t, g.detach())`
- via geometry: target `cos(t.detach(), g)`

In this pair the caption's influence through the sampling is ~300× (Exp2) to ~1,000× (Exp1) smaller than its
influence through the text vector.

---



## 9. What this implies

The caption fails to steer feature extraction for three compounding reasons, plus one about the objective:

1. **Location barely matters in the features being sampled.** Last-layer CLIP tokens are 85% shared.
2. **Mean pooling cancels the local changes that remain.**
3. **The caption's effect on** `g` **is not aligned with matching that caption.** `cos(t, g(t, image))` has no term that
  checks the sampled evidence against the caption.
4. **The objective doesn't ask for it.** In-batch ranking is already solved by global appearance.

Directions that address these (hard negatives, phrase-level local matching, earlier-layer or higher-resolution
features, part-mask supervision, longer captions) are discussed in `experiments/README.md` §6.

---



## 10. Reproducing

Run after the setup cells of `experiments/gradcam.ipynb`. They define `load`, `query`, `gallery`, `transform`,
`device` and `clip`.

```python
import random
from torch.utils.data import DataLoader
from t2i_reid.data import ImageDataset, TextDataset
from t2i_reid.utils import t2i_metrics


@torch.no_grad()
def dilution(m, N=64, seed=0):
    """Stage-by-stage effect of the caption on one image's branch: own caption (A) vs another vehicle's (B)."""
    random.seed(seed)
    idx = random.sample(range(len(query)), N)
    other = [random.choice([j for j in range(len(query)) if query[j][0] != query[i][0]]) for i in idx]
    V = m.encode_image(torch.stack([transform(Image.open(gallery[i][1]).convert('RGB')) for i in idx]).to(device))
    ta = m.encode_text(clip.tokenize([query[i][1] for i in idx], truncate=True).to(device))
    tb = m.encode_text(clip.tokenize([query[j][1] for j in other], truncate=True).to(device))
    values = m.deform.project_values(V[:, 1:])
    (la, wa), (lb, wb) = m.offsets(ta[0], ta[1], V), m.offsets(tb[0], tb[1], V)
    Da, Db = m.deform(values, la, wa), m.deform(values, lb, wb)
    g = lambda D: V[:, 0] + m.gamma * D.mean(1)
    shift = (la - lb).norm(dim=-1) * 14
    v = values.permute(0, 3, 4, 1, 2).reshape(N, 196, -1).float()                     # heads concatenated
    vn, off = F.normalize(v, dim=-1), ~torch.eye(196, dtype=bool, device=device)
    return {
        'caption cos': F.cosine_similarity(ta[2], tb[2]).mean(),
        'shift mean': shift.mean(), 'shift weighted': (shift * wa).sum() / wa.sum(),
        'shift p95': shift.flatten().quantile(0.95),
        'top point weight': wa.max(-1).values.mean(),
        'value similarity': (vn @ vn.transpose(1, 2))[:, off].mean(),
        'shared energy': (v.mean(1).norm(dim=-1) ** 2 / v.norm(dim=-1).pow(2).mean(1)).mean(),
        'per-query cos': F.cosine_similarity(Da, Db, dim=-1).mean(),
        'per-query change': ((Da - Db).norm(dim=-1) / Da.norm(dim=-1)).mean(),
        'pooled change': ((Da.mean(1) - Db.mean(1)).norm(dim=-1) / Da.mean(1).norm(dim=-1)).mean(),
        'coherence': ((Da - Db).mean(1).norm(dim=-1) / (Da - Db).norm(dim=-1).mean(1)).mean(),
        'branch size': ((m.gamma * Da.mean(1)).norm(dim=-1) / V[:, 0].norm(dim=-1)).mean(),
        'g change': ((g(Da) - g(Db)).norm(dim=-1) / g(Da).norm(dim=-1)).mean(),
        'score A,gA': F.cosine_similarity(ta[2], g(Da)).mean(),
        'score A,gB': F.cosine_similarity(ta[2], g(Db)).mean(),
    }


@torch.no_grad()
def fixed_caption_eval(m, caption):
    """Full test-set ranking with every gallery image's g built from ONE fixed caption."""
    autocast = lambda: torch.autocast('cuda', dtype=torch.bfloat16)
    tokenize = lambda c: clip.tokenize(c, truncate=True)[0]
    t, q_pids, gs, g_pids = [], [], [], []
    with autocast():
        for b in DataLoader(TextDataset(query, tokenize), batch_size=1024, num_workers=8):
            t.append(m.encode_text(b['caption'].to(device))[2].float()), q_pids.append(b['pid'])
        fixed = m.encode_text(clip.tokenize([caption], truncate=True).to(device))
        for b in DataLoader(ImageDataset(gallery, transform), batch_size=256, num_workers=8):
            V = m.encode_image(b['image'].to(device))
            loc, w = m.offsets(fixed[0].expand(len(V), -1, -1), fixed[1].expand(len(V), -1), V)
            D = m.deform(m.deform.project_values(V[:, 1:]), loc, w)
            gs.append((V[:, 0] + m.gamma * D.mean(1)).float()), g_pids.append(b['pid'])
    sim = F.normalize(torch.cat(t), dim=-1) @ F.normalize(torch.cat(gs), dim=-1).t()
    return t2i_metrics(sim, torch.cat(q_pids).to(device), torch.cat(g_pids).to(device))


m = load('exp2_patch_query (best, epoch 70)')
print({k: float(v) for k, v in dilution(m).items()})
print(fixed_caption_eval(m, ''))
```

Runtime on one MI300X: `dilution` takes a few seconds per model, and `fixed_caption_eval` ~1 minute per caption.