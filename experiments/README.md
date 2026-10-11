# Text-guided deformable sampling on T2I-VeRW: what was tried, and why the text doesn't steer it

This document covers the dataset, the shared setup, the three runs so far (Experiment 1, Experiment 2, and Experiment
2's no-text control), the evidence that the caption has no measurable effect on where the image is sampled, the
reasons for that, and what could change it.

Per-experiment specs: `experiments/exp1/README.md` (this checkout) and `experiments/exp2/README.md` (branch
`exp2-image-enrich`). Tools: `experiments/gradcam.ipynb` (interactive Grad-CAM / sampling viewer) and
`experiments/truncated_captions.csv` (every caption CLIP truncates).

---

## 0. Summary

- **Question.** Can a caption tell a deformable attention *where* to look in a vehicle image, so the image vector
  captures the details the caption describes (stickers, roof rails, lights)?
- **Result so far: no.** Three runs, all single-seed:

  | Run | Best R1 / mAP (epoch) | Final R1 / mAP (epoch) |
  |---|---|---|
  | Exp1: text → spatial tokens → offsets | 47.03 / 26.85 (80) | 35.83 / 25.36 (200) |
  | Exp2: patches ← caption → offsets | 48.93 / 28.87 (70) | 45.66 / 28.34 (100) |
  | Exp2 control: same network, no caption | 48.23 / 28.90 (70) | 45.62 / 28.44 (100) |
  | Paper: IRRA / PFCVR (T2I-VeRW Table IV) | 47.3 / 22.8, 55.2 / 26.2 | |

- **The control matches Exp2** at every evaluation.
- **Sampling every gallery image with one fixed caption** (empty, or a random unrelated one) instead of each query's
  own caption **leaves retrieval unchanged**: Exp2 48.57 vs 48.93 R1, Exp1 47.14 vs 47.03 R1 (§4.2).
- **Why.** Each stage shrinks the caption's effect:
  - The caption moves the sampling points by only ~0.5 patch.
  - The points read CLIP last-layer patch tokens, which are ~85% the same vector everywhere in an image.
  - Averaging over 196 queries removes a further ~4×.
  - The caption ends up changing the image vector `g` by 1.6% (Exp2) or 0.3% (Exp1).
  - Even that change does not make `g` agree better with the caption: the score is unchanged at the 5th decimal.
  - Underneath all of this, the training task is already solved by global appearance (in-batch R1 reaches 0.999), so
    the loss never rewards using the text.
- **What to try next** (§6): hard negatives (lookalike vehicles in a batch), phrase-level local matching instead of
  a pooled image vector, features where location matters (earlier CLIP layers or higher resolution), and part-mask
  supervision of the sampling.

---

## 1. Task, data, protocol

### 1.1 Task

Text-to-image vehicle re-identification. The query is a free-text description of a vehicle; the model ranks every
gallery image so that images of that vehicle come first. **Train and test vehicles are disjoint**, so the model can't
memorise identities. It must learn a matching function that generalises to unseen vehicles.

### 1.2 Dataset: T2I-VeRW (our annotation file)

`/mnt/data/ishant/datasets/T2I-VeRW/annotations/reid_with_mask_prompt_and_boxes_filepath_prefixid_idsplit_70_30.json`,
split 70/30 by vehicle ID.

| | Train | Test (`val` split) |
|---|---|---|
| Images | 10,264 | 4,404 (the gallery) |
| Captions | 10,264 (1 per image) | 4,404 (the queries; 1 per image) |
| Vehicle IDs | 1,797 | 769 |
| Images per ID | 3–8 (mean 5.71, median 6) | 3–8 (mean 5.73, median 6) |

- **Totals:** 14,668 images and captions. No ID appears in both splits (verified).
- **No separate validation split.** `val` is the test set, so `model_best.pth` is selected on test mAP. That is
  optimistic; the final-epoch numbers are the honest ones.
- **Differs from the paper's split:** the paper has 10,265 / 1,251 train and 4,403 / 545 test. The paper also uses
  384×384 images; we use 224×224. So comparisons with Table IV are approximate.
- **Extra fields per record:** a 24×24 vehicle mask, and `boxes/*.json` with 24×24 part masks (windows, lights,
  wheels, mirrors, roof, doors). The `prompt` field is "A photo of a car." for every record, so it's unused.

**Captions.**
- **Length:** median 49 words (range 9–128), median 62 CLIP tokens.
- **Truncation:** CLIP keeps 77 tokens (start + 75 BPE pieces + end), so longer captions lose their end:

  | | Captions cut | IDs with ≥1 cut caption | IDs with every caption cut | Tokens lost (median / mean / max) |
  |---|---|---|---|---|
  | Train | 2,656 / 10,264 (25.9%) | 1,401 / 1,797 (78%) | 6 (333, 543, 1441, 9606, 13445, 13811) | 10 / 12.2 / 93 |
  | Test | 1,158 / 4,404 (26.3%) | 598 / 769 (78%) | 1 (14749) | 10 / 12.3 / 71 |

  The cut text is mostly localised detail: *rear, spoke, roof, wheels, mirrors, turn signals, windshield, sticker,
  bumper*. Those are the cues text-guided sampling is supposed to use. All cut captions, with kept and cut text, are
  in `experiments/truncated_captions.csv`.

### 1.3 Evaluation protocol

- **Queries and gallery:** each of the 4,404 test captions is a query against all 4,404 test images.
- **Correct match:** any gallery image with the query's vehicle ID, including the image the caption was written for
  (CUHK-PEDES protocol). On average a query has ~5.7 correct images.
- **Metrics:** R1/R5/R10/R50, mAP and mINP over the full ranking (`utils/metrics.py:t2i_metrics`).
- **`dual_*` metrics:** every run also reports these, computed as `cos(t, CLS)` from the *same fine-tuned backbone*
  with the deformable branch switched off at evaluation (see §4.6 for why this is not a no-cross-attention baseline).

---

## 2. Shared setup

### 2.1 Model pipeline

Shapes: d = 512, 196 = 14×14 patches (224 px, 16-px patches), 77 text tokens, H = 8 deformable heads, P points per head.

1. **CLIP ViT-B/16, fine-tuned.**
   - Image → 197 tokens (CLS + 196 patches), projected to 512.
   - Caption → 77 tokens projected to 512; `t` = the token at the end-of-text position.
2. **Offsets** (this is where the experiments differ, §3): for each of the 196 patch queries, predict H×P sampling
   locations `(x, y)` and H×P weights (softmax over P).
3. **Deformable sampling.** Value map = `Linear(patch tokens)`, split into 8 heads of 64 channels on the 14×14 grid.
   Each query bilinearly samples its points (zero padding off the map), weights them, concatenates heads, then
   `out_proj` gives `D` [196, 512].
4. **Pooling:** `g = CLS + γ · mean₁₉₆(D)`, with γ a trainable scalar initialised to 0.
5. **Score:** `s(caption, image) = cos(t, g)`.

**Why `g = CLS + γ · mean(D)`.**
- **`mean(D)`** turns the 196 per-query vectors into one, so the score can be a single cosine.
- **Adding to `CLS` with γ = 0 at the start** keeps pretrained CLIP intact. At step 0, `g = CLS` exactly, so the model
  *is* CLIP and starts in CLIP's aligned text–image space (zero-shot R1 3.11 on this split).
- **The deformable branch starts random.** If it replaced CLS (the `pool: mean` option, unused), the step-0 score
  would be `cos(t, noise)`. Its large early gradients would also damage the backbone.
- **γ acts as a learned gate.** At step 0, γ's gradient `∂L/∂g · mean(D)` is non-zero, so γ moves first. The branch's
  own weights receive gradient scaled by γ, so they start learning only once γ ≠ 0. This is the zero-init residual
  trick (ReZero, LayerScale, ControlNet's zero-conv).
- **The sign of γ means nothing.** `γ · mean(W x + b)` equals `(−γ) · mean((−W) x − b)`, so `out_proj` absorbs it.
  Which sign training lands on is decided by the random init in the first steps: Exp2 ended at −0.237, the control
  at +0.241.

**Pairwise scoring.**
- **With a caption-dependent `g`** (Exp1, Exp2), the model is a cross-encoder:
  - Training scores all B² caption–image pairs of a batch.
  - Evaluation scores all 4,404 × 4,404 = **19.4M pairs** (~21–23 min on one MI300X). CLIP runs once per caption
    and per image; steps 2–5 run per pair.
- **With a caption-independent `g`** (the control), the model is a dual encoder: one `g` per gallery image, then one
  cosine matrix (seconds).

### 2.2 Training

| Item | Setting |
|---|---|
| Loss | SDM (IRRA's identity-aware KL between the softmax of `sim/τ` and the same-ID target distribution, both directions, τ = 0.02) + ID loss (shared `Linear(512 → 1797)` on `g` and `t`; discarded at test). Weights 1 and 1 |
| Batch | 80, last partial batch dropped, so 128 iterations per epoch |
| Augmentation | resize 224 (bicubic), pad 10 + random crop, random erasing p = 0.5, **no horizontal flip** (captions name sides) |
| Optimiser | AdamW β = (0.9, 0.999), weight decay 4e-5 (none on 1-D params and learned tokens); LR 1e-5 for CLIP, 1e-4 for new modules; grad clip 1.0 |
| Schedule | linear warmup from 0.1× LR (5% of training), then cosine to 0 |
| Precision | fp32 weights, bf16 autocast |
| Seed | 1 (single seed per run) |
| Model selection | `model_best.pth` = best test mAP (no val split); `model_final.pth` = last epoch |

**Training diagnostics** (logged every 10 steps):
- `offset_disp`: mean distance of a sampling point from its query's patch centre, in patches.
- `offset_text_std`: for a fixed image, the standard deviation of a point's position across the batch's captions, in
  patches. 0 means the caption has no effect on where the image is sampled.
- `gamma`.
- `batch_t2i_r1`: in-batch text→image R1.

---

## 3. Experiments

All runs use the setup above. Logs are in `logs/<run>/` (`train_log.txt`, `model_best.pth`, `model_final.pth`,
`checkpoint_latest.pth`, `wandb/`); Slurm logs are in `logs/slurm/`.

### 3.1 Experiment 1: text → spatial tokens → offsets

- **Offsets:**
  1. Caption tokens cross-attend to the image patches (4 blocks), giving image-enriched text.
  2. 196 learned spatial tokens (sin-cos init, one per patch) cross-attend to the enriched text (2 blocks).
  3. An offset head on each spatial token outputs 8 heads × **4 points**.
- **Offset init:** the Deformable-DETR star. Offset weights start at 0; point p of head h sits p+1 patches along
  direction 2πh/8.
- **Schedule:** 200 epochs (25,600 steps), warmup 10 epochs, evaluation every 20 epochs.
- **Cost:** ~2.2 s/step, 150 GB peak memory; ~23 min per evaluation.
- **Code and logs:** config `configs/exp1_baseline.yaml`, run `logs/exp1_baseline`, wandb
  [`ca0fhxrz`](https://wandb.ai/staghorn/t2i-reid/runs/ca0fhxrz).

| Epoch | 20 | 40 | 60 | **80** | 100 | 120 | 140 | 160 | 180 | 200 |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 48.52 | 48.73 | 47.73 | **47.03** | 40.08 | 39.24 | 38.51 | 37.58 | 35.56 | 35.83 |
| mAP | 23.72 | 25.27 | 26.20 | **26.85** | 24.75 | 25.05 | 25.17 | 25.56 | 25.30 | 25.36 |
| mINP | 3.43 | 4.56 | 5.59 | 6.54 | 6.47 | 7.01 | 7.95 | 8.51 | 8.96 | 9.07 |
| dual R1 | 48.64 | 48.00 | 45.05 | 41.58 | 33.81 | 33.40 | 30.36 | 31.88 | 29.86 | 30.02 |
| dual mAP | 23.69 | 24.72 | 24.07 | 22.22 | 18.92 | 18.59 | 17.74 | 18.56 | 17.92 | 18.15 |
| γ | 0.063 | 0.138 | 0.201 | 0.252 | 0.302 | 0.336 | 0.358 | 0.372 | 0.377 | 0.378 |
| offset_text_std | 0.006 | 0.011 | 0.039 | 0.112 | 0.357 | 0.364 | 0.270 | 0.178 | 0.169 | 0.173 |

- **Overfitting:** R1 peaks early and falls sharply after epoch 80, while mAP and mINP keep improving. 200 epochs was
  too long, so Exp2 used 100.
- **Branch vs CLS:** at epoch 20 the model and its CLS-only ranking are equal (γ is still small). The gap that opens
  later comes mostly from the CLS-only ranking getting worse, as the branch takes over part of `g`.
- **Text barely moves the points:** `offset_text_std` stayed ≤ 0.04 for 60 epochs and was 0.11 at the best epoch.
- **wandb history:** the wandb run still holds all 200 epochs. Clipping it to 100 is pending: rewind isn't enabled on
  this account, and the alternative (copy steps ≤ 12,800 to a new run, delete the old one) is waiting on approval.

### 3.2 Experiment 2: patches ← caption → offsets

- **Offsets:** each CLIP patch token, plus a 2-D sin-cos position scaled by a learnable 0.25, cross-attends to the
  caption tokens (4 blocks, padding masked). The text-conditioned patch then predicts its own 8 heads × **16 points**.
  There are no spatial tokens.
- **Sampling input:** sampling still reads the original CLIP patch values, so the caption acts only through *where*
  and *how much* each query samples.
- **Offset init:** points spaced evenly out to 4 patches along each head's direction. With P = 16, the Exp1 init would
  have put most points off the map.
- **Schedule:** 100 epochs, warmup 5, evaluation every 10 epochs.
- **Cost:**
  - Dense bilinear sampling, the same result as `grid_sample` (checked) but 3.5× faster backward.
  - Activation checkpointing over 1,600-pair chunks, the same gradients (checked).
  - Together: 2.1 s/step, 60 GB peak memory; ~21.5 min per evaluation.
- **Code and logs:** branch `exp2-image-enrich` (`model/patch_query.py`, `configs/exp2_patch_query.yaml`); run
  `logs/exp2_patch_query`; wandb [`z640v8vy`](https://wandb.ai/staghorn/t2i-reid/runs/z640v8vy).

### 3.3 Experiment 2 control: no caption

- **Change from Exp2:** the cross-attention reads one learned token instead of the caption. With a single key the
  attention is constant, so each block reduces to a bias plus FFN, and the offsets depend on the image only.
- **Everything else is identical,** including the 16 points and the 4 blocks.
- **Scoring:** `g` doesn't depend on the caption, so the control trains and evaluates as a dual encoder. It computes
  the same function, cheaper: 0.23 s/step, 12.8 GB.
- **Purpose:** **Exp2 minus the control is the effect of the text on the sampling geometry.**
- **Code and logs:** branch `exp2-control-no-text` (`configs/exp2_control_no_text.yaml`); run
  `logs/exp2_control_no_text`; wandb [`cc4wn3hi`](https://wandb.ai/staghorn/t2i-reid/runs/cc4wn3hi).

### 3.4 Exp2 vs control, every evaluation

| Epoch | 10 | 20 | 30 | 40 | 50 | 60 | **70** | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| Exp2 R1 | 44.85 | 47.28 | 51.32 | 51.00 | 51.09 | 50.43 | **48.93** | 46.62 | 45.98 | 45.66 |
| Control R1 | 43.05 | 48.80 | 48.50 | 52.23 | 50.07 | 49.59 | **48.23** | 46.87 | 45.89 | 45.62 |
| Exp2 mAP | 22.26 | 23.66 | 25.35 | 26.83 | 27.50 | 27.92 | **28.87** | 28.31 | 28.41 | 28.34 |
| Control mAP | 21.34 | 24.31 | 24.63 | 26.65 | 27.38 | 28.14 | **28.90** | 28.49 | 28.41 | 28.44 |
| Exp2 mINP | 2.60 | 3.87 | 4.24 | 5.48 | 6.17 | 6.97 | 8.13 | 8.34 | 8.71 | 8.72 |
| Control mINP | 2.62 | 4.04 | 4.27 | 5.21 | 6.01 | 7.17 | 8.39 | 8.55 | 8.69 | 8.80 |
| Exp2 dual R1 / mAP | 44.96 / 22.28 | 47.23 / 23.61 | 50.57 / 25.13 | 50.14 / 26.06 | 48.75 / 25.86 | 47.41 / 25.45 | 44.89 / 25.16 | 42.80 / 24.13 | 41.71 / 23.88 | 41.42 / 23.83 |
| Control dual R1 / mAP | 42.96 / 21.34 | 49.23 / 24.37 | 48.91 / 24.60 | 51.77 / 26.27 | 48.61 / 25.97 | 48.64 / 26.24 | 45.91 / 25.81 | 43.73 / 24.92 | 42.62 / 24.53 | 42.10 / 24.45 |
| Exp2 γ | −0.024 | −0.067 | −0.100 | −0.143 | −0.175 | −0.201 | −0.220 | −0.232 | −0.236 | −0.237 |
| Control γ | +0.026 | +0.065 | +0.096 | +0.139 | +0.175 | +0.203 | +0.223 | +0.235 | +0.240 | +0.241 |
| Exp2 offset_text_std | 0.025 | 0.052 | 0.358 | 0.383 | 0.340 | 0.451 | 0.482 | 0.560 | 0.582 | 0.563 |

- **Best epoch differs by metric.** R1 peaks at epochs 30–40 (Exp2 51.3, control 52.2), but mAP peaks at epoch 70,
  which is the selected checkpoint.
- **Exp2 beats PFCVR's mAP** (28.9 vs 26.2), and so does the control. R1 is still below PFCVR (55.2).

---

## 4. Evidence that the text does not steer the sampling

### 4.1 The control matches Exp2

- At the selected epoch (70): Exp2 48.93 / 28.87 vs control 48.23 / 28.90 (R1 / mAP).
- At the final epoch: 45.66 / 28.34 vs 45.62 / 28.44.
- Over the 10 evaluations neither run leads consistently, and the gaps are about what a seed change would produce.
- The control costs ~9× less per training step and ~4,400× less at evaluation.

### 4.2 Fixed-caption evaluation: the query's own caption is not needed

The test: compute every gallery image's sampling offsets from **one fixed caption** instead of the query's caption,
then rank with the query's `t` as usual. The model becomes a dual encoder, so a full evaluation takes ~1 minute. If
the caption-specific geometry mattered, retrieval should drop.

| Model (best checkpoint) | Offsets from the query's own caption (normal) | Offsets from an empty caption | Offsets from one random caption |
|---|---|---|---|
| Exp2 (ep 70) R1 / mAP / mINP | 48.93 / 28.87 / 8.13 | 48.57 / 28.82 / 8.14 | 48.64 / 28.87 / 8.19 |
| Exp1 (ep 80) R1 / mAP / mINP | 47.03 / 26.85 / 6.54 | 47.14 / 26.86 / 6.54 | 47.12 / 26.86 / 6.54 |

**No drop.** The geometry the caption produces is irrelevant to retrieval. Sampling the image the same way for every
query works just as well, which is exactly what the control does.

### 4.3 γ ignores the text

|γ| follows the same curve in Exp2 and the control (§3.4), within 0.004 at every evaluation. The jump in
`offset_text_std` at epoch 30 (0.05 → 0.36), when the caption starts moving the points, leaves no trace in γ. The
model weights the deformable branch the same whether or not the branch can see the caption. Exp1 shows the same
pattern: γ grows smoothly while `offset_text_std` swings between 0.006 and 0.36.

### 4.4 Stage-by-stage dilution

Setup: 64 random test images, best checkpoints. For each image, its own caption (A) is compared with a random
caption of a different vehicle (B), with the image held fixed.

| Stage | Measure | Exp1 | Exp2 | Control |
|---|---|---|---|---|
| Caption | cos(`t_A`, `t_B`) | 0.02 | 0.02 | 0.01 |
| Sampling points | mean point shift A vs B (patches) | 0.13 | 0.53 | 0 |
| | 95th percentile shift (patches) | 0.45 | 2.09 | 0 |
| | weight of each head's top point (1/P = uniform) | 0.86 (of 4) | 0.84 (of 16) | 0.76 (of 16) |
| Sampled values | mean cosine between value tokens of one image | 0.86 | 0.86 | 0.84 |
| | share of value energy in the image's mean token | 85% | 85% | 82% |
| Per-query output | cos(`D_A[q]`, `D_B[q]`) | 0.9986 | 0.9914 | 1 |
| | relative change of `D[q]` | 3.5% | 10.1% | 0 |
| Mean over 196 | relative change of `mean(D)` | 0.42% | 2.5% | 0 |
| | coherence of query changes (1 = aligned, 0.07 = random) | 0.14 | 0.24 | — |
| Image vector | ‖γ·mean(D)‖ / ‖CLS‖ | 0.85 | 0.91 | 0.91 |
| | relative change of `g` | 0.26% | 1.6% | 0 |
| Score | cos(`t_A`, `g` from A) vs cos(`t_A`, `g` from B) | 0.58475 vs 0.58472 | 0.59333 vs 0.59332 | equal |

How to read it:

1. **The input signal is strong.** Two captions of different vehicles are nearly orthogonal (cosine 0.02).
2. **The points move little.** In Exp2 they move ~half a patch on average (Exp1: an eighth). Each head
   effectively uses one point: the top point carries 84–86% of the weight.
3. **Where they move barely matters.** Last-layer CLIP patch tokens have already mixed in global information
   through self-attention. 85% of every value token's energy is the same image-wide vector, so a point half a
   patch, or two patches, away reads nearly the same thing. Each query's output changes by only 3.5% (Exp1) or 10%
   (Exp2). **This is the largest loss, and it happens before any averaging.**
4. **Averaging removes a further ~4–8×.** The queries' changes only partly agree in direction (coherence 0.14–0.24),
   so most cancel in the mean.
5. **The branch is large, but its text-dependent part is not.** ‖γ·mean(D)‖ is 85–91% of ‖CLS‖, so the deformable
   branch is a big part of `g`. But the caption changes `g` by only 1.6% (Exp2) or 0.26% (Exp1).
6. **What survives doesn't help matching.** The own caption scores the same against `g` built from its own caption
   as against `g` built from another vehicle's caption, to the 5th decimal.

### 4.5 The training task is solved without detail

In-batch text→image R1 (`batch_t2i_r1`) reaches ~0.99 by epoch 30–60 and 0.999–1.000 by the end in all three runs.
With 80 random vehicles per batch, global appearance (colour, type, shape) is enough to rank the right image first.
So the loss has almost no gradient left that would reward reading a sticker or a roof rail.

### 4.6 About the `dual_*` "baseline"

- **What `dual_*` is:** `cos(t, CLS)` of the same backbone with the branch removed at evaluation. It is lower than the
  full model (e.g. Exp2 ep 70: 44.89 vs 48.93 R1).
- **Why it isn't a fair baseline:** the backbone was trained with the branch attached, so `CLS` alone was never
  trained to be the final image vector. The gap shows the branch matters *to that trained model*. It says nothing
  about the text, since the control shows the same gap (45.91 vs 48.23).
- **No proper baseline exists yet.** A plain CLIP dual encoder trained with SDM + ID and no deformable branch has
  never been run to completion (job 1796 was cancelled at epoch 1). Without it, we can't tell whether the image-only
  deformable branch beats a properly trained baseline, or whether ~48 R1 / ~29 mAP is simply what this backbone and
  recipe reach.

### 4.7 Qualitative: `experiments/gradcam.ipynb`

The notebook shows, for one image under caption A and caption B:
- Grad-CAM on the input of CLIP's last visual block, for three targets: the model score, the CLS-only score, and
  their difference.
- The sampling points of one chosen patch query.
- The density of all sampling points, and the per-query point shift between the captions.
- Word saliency split into the path through `t` and the path through the sampling geometry.
- `‖CLS‖` vs `‖γ·mean(D)‖`, and `cos(g_A, g_B)`.

In the example checked (Exp2, query 0), the saliency through the geometry was ~300× smaller than through `t`
(0.0013 vs 0.42), and `cos(g_A, g_B)` = 0.99998.

---

## 5. Why the text doesn't steer the sampling

1. **The sampled features are nearly the same everywhere.** The branch samples CLIP's *last-layer* patch tokens.
   By then they are dominated by an image-wide component (85% of their energy), so changing *where* you sample
   changes little *what* you read. This caps what any offset predictor can achieve, however well it uses the text.
2. **Mean pooling cancels what's left.** A caption detail (a sticker covering two patches) should change a few
   queries. Averaged with ~190 unchanged ones, and partly cancelling, the change shrinks a further 4–8×.
3. **The loss gives no reason to use the text.** With random in-batch negatives the task is solved by global
   appearance (in-batch R1 0.999). The image-only path is easy and already discriminative. The text-dependent path is
   long (offsets → bilinear weights on a smooth map → mean → γ) and its gradients are tiny.
4. **With `cos(t, g(t, image))`, text dependence can hurt.** A `g` that bends toward whatever caption it is paired with
   raises the score of wrong pairs as much as right ones. Nothing in the score checks that the evidence found at the
   sampled location actually matches the caption. The safest solution for the model is to ignore the caption, and
   that is what it learned (§4.4 row 6).
5. **Truncation removes the localised cues.** In 26% of captions, the part dropped at 77 tokens is mostly the
   fine-grained, located detail.

---

## 6. What could make text guide the sampling

Ranked by how directly each attacks a cause above.

1. **Make detail necessary: hard negatives** (cause 3).
   - Build batches containing lookalike vehicles: same colour and type, different identity. Mine them from the
     control's own image embeddings, e.g. a k-nearest-neighbour ID sampler.
   - Global appearance then stops being enough, and the loss starts rewarding detail.
   - Without this, the other changes get no training signal.
2. **Compare local evidence with local text instead of pooling** (causes 2 and 4).
   - Split the caption into phrases ("two silver stickers upper-right windshield", "black roof rails").
   - Each phrase predicts where to sample, and its score is `cos(phrase_k, features sampled for phrase_k)`.
   - The total score is the global `cos(t, CLS)` plus an aggregate of the phrase scores.
   - Sampling the right place then directly raises the matching score, and for a wrong vehicle the sampled region
     won't match the phrase. This removes both the averaging and the "bend `g` toward the text" problem.
   - The `exp3-phrase-queries` branch was set up for this.
3. **Sample features where location matters** (cause 1).
   - Sample from an intermediate CLIP layer (e.g. 6–9), whose tokens are still local, or from several layers.
   - Or use higher resolution: 384 px gives a 24×24 grid (the paper also uses 384).
   - Cheapest version: subtract each image's mean token from the value map before sampling.
4. **Supervise the geometry with the part masks** (causes 1 and 3). For captions or phrases that mention a part
   (windows, lights, wheels, mirrors, roof, doors), add an auxiliary loss that pushes sampling weight inside that part's
   24×24 mask. This gives the offsets a signal the contrastive loss never will.
5. **Stop dropping caption details** (cause 5). Encode each sentence separately (captions are usually 2–3 sentences),
   or use a longer-context text encoder such as Long-CLIP (248 tokens).
6. **Smaller fixes.**
   - Spread each head's attention over its points with an entropy penalty (each head currently uses one of 16).
   - Replace the mean over queries with text-weighted pooling.
   - Use an ITM head on fused features with hard negatives (ALBEF / RaSa style) instead of `cos(t, g(t, image))`.

**Recommendation: 1 + 2 together.** Hard negatives create the need for detail; phrase-level local matching gives the
model a way to profit from text-guided sampling. 3 is a cheap add-on to either. Any one alone will likely land back
at the control's numbers, because the current objective doesn't reward using the text.

**Missing baseline:** before or alongside this, train the plain dual encoder (`model.arch: dual_encoder`, same recipe)
so the image-only deformable branch can be judged against a properly trained baseline.

---

## 7. Caveats

- **Single seed per run.** Differences under ~1 R1 are within plausible seed noise; this hasn't been measured.
- **Checkpoint selection uses the test set** (there is no val split). Prefer final-epoch numbers for claims.
- **Our split and image size differ from the paper's** (§1.2), so Table IV comparisons are approximate.
- **The dilution numbers in §4.4 come from 64 image–caption pairs** per model. The fixed-caption evaluation in §4.2
  uses the full test set.

---

## 8. Where things are

| What | Where |
|---|---|
| Exp1 code | this checkout (`model/text_guided.py`, `model/models.py`, `train.py`), also committed on branch `exp2-image-enrich` (d65d8ac) |
| Exp2 code | branch `exp2-image-enrich` (57e2cab): `model/patch_query.py`, `configs/exp2_patch_query.yaml`, `experiments/exp2/README.md`. `model/patch_query.py` and the Exp2 `model/text_guided.py` are copied into this checkout for the notebook |
| Control config | branch `exp2-control-no-text`: `configs/exp2_control_no_text.yaml` |
| Runs | `logs/exp1_baseline`, `logs/exp2_patch_query`, `logs/exp2_control_no_text`; Slurm logs in `logs/slurm/` |
| wandb | project `staghorn/t2i-reid`: `ca0fhxrz` (Exp1), `z640v8vy` (Exp2), `cc4wn3hi` (control) |
| Viewer | `experiments/gradcam.ipynb` |
| Truncated captions | `experiments/truncated_captions.csv` (columns: split, id, id_captions, id_captions_cut, file_path, words, clip_tokens, tokens_cut, pct_cut, kept_text, cut_text, caption) |
