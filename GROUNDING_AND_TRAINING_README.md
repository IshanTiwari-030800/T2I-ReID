# Grounded slot retrieval for text-to-image ReID: data, training, results

This file is self-contained. It assumes no knowledge of the project. Parts 1-9 explain; the appendix holds the source code.

**Contents**
1. Task and status
2. Terms and symbols
3. Building the grounding data
4. From grounding data to a training batch
5. The model
6. The losses
7. Optimisation
8. Evaluation
9. Results so far, open problems, and what CUHK-PEDES still needs
Appendix: source code

---

## 1. Task and status

**Task.** Text-to-image re-identification: given a caption, rank a gallery of photos so that photos of the described identity (a vehicle or a person) come first. Train and test identities are different.

**Baseline idea.** CLIP turns the caption into one vector and the image into one vector, and ranks by cosine similarity. Small details ("white shoes", "two stickers on the windshield") are easily lost in a single vector.

**Our idea.** Keep that global match and add a phrase-level match. Each image also gets K = 8 "slot" vectors that can each look at a different region. Each caption phrase is compared with the slots. "Grounding data" (which box each phrase refers to) teaches the slots where to look, and whether a phrase is visible in an image at all.

**Two constraints.**
- Image features never depend on the text. The gallery is encoded once and cached.
- Boxes are used only in the training losses. No boxes are needed at test time.

| Dataset | Grounding data | Training |
|---|---|---|
| T2I-VeRW (vehicles) | done | done, results in part 9 |
| CUHK-PEDES (people) | done (Slurm job 7957, 15 Dec 2026) | done (Slurm job 7976, 16 Dec 2026): `configs/slot_retrieval_cuhk.yaml`, loader adapted |

Everything in parts 4-8 describes the code as it ran on T2I-VeRW.

**Dataset sizes**

| | T2I-VeRW | CUHK-PEDES |
|---|---|---|
| Images | 14,668 | 40,206 |
| Identities | 1,797 train + 769 test | 13,003 |
| Captions per image | 1 | 2 (9 images have 4 to 10); 80,440 in total |
| Images per identity | about 5.7 on average | mostly 2 (5,227 ids), 3 (2,496) or 4 (4,649) |
| Split | 10,264 train / 4,404 test images | no split file on disk |

On T2I-VeRW the test split is called `val` in the annotation file. Every test image is both a gallery image and the source of one query caption.

---

## 2. Terms and symbols

| Term | Meaning |
|---|---|
| phrase | one detail copied from a caption, e.g. "a pair of white shoes" |
| object | short singular form used to search the image, e.g. "white shoe" |
| count | how many boxes the phrase should get, e.g. 2 |
| part | fixed category the phrase belongs to, e.g. `shoes` |
| part box | region of the part; the image is cropped to it before searching |
| value box | box found for the object inside that crop; this is the grounding |
| own image | the photo the caption was written for |
| cross image | another photo of the same identity |
| slot | one of K = 8 image vectors, each tied to a few sampled locations |

| Symbol | Shape | Meaning |
|---|---|---|
| B | | images per GPU (40) |
| N | | images over all GPUs (80) |
| J | | phrases in the batch on one GPU |
| K, D | 8, 512 | slots, embedding size |
| g | [B, D] | global image vector (CLIP CLS token) |
| t | [B, D] | global caption vector (CLIP end-of-text token) |
| s_k | [B, K, D] | slot vectors, L2-normalised |
| v_k | [B, K] | slot visibility, 0 to 1 |
| p_j | [J, D] | phrase vectors, L2-normalised |
| a_jk | [J, N, K] | how much phrase j uses slot k of an image |
| w_j | [J, N] | confidence that phrase j is visible in an image |

---

## 3. Building the grounding data

### 3.1 Step 1: parse the caption with an LLM

Model: `Qwen/Qwen3-4B-Instruct-2507`, greedy decoding, one worked example in the prompt. Output: `{part: [[text, object, count], ...]}`.

Example (CUHK-PEDES):

> "He has on a blue shirt with a blue back pack on his pack. He also has on black shorts and sneakers."

```json
{"person": [["he", "he", 1]],
 "upper_clothes": [["blue shirt", "blue shirt", 1]],
 "lower_clothes": [["black shorts", "black shorts", 1]],
 "bag": [["blue back pack on his pack", "blue backpack", 1]],
 "shoes": [["sneakers", "sneaker", 2]]}
```

Rules:
- "Three stickers" is 3. "A pair of shoes" or a plain plural is 2. "Pants", "shorts" and "glasses" are 1, because they are one object. "Five-spoke wheel" is not a count.
- Output that is not valid JSON in the expected form is retried up to 3 times with temperature 0.5. If it still fails, the caption is stored with `parsed: null` and is not grounded. On T2I-VeRW, 16 of 14,668 captions failed.
- A few objects are forced into the right part by regular expressions (e.g. anything ending in "sneaker" goes to `shoes`).

Parts:
- **T2I-VeRW (19):** body, hood, roof, windshield, rear_window, side_windows, grille, headlights, tail_lights, other_lights, front_bumper, rear_bumper, trunk, doors, mirrors, wheels, dashboard, interior, other.
- **CUHK-PEDES (14):** person, hair, face, hat, upper_clothes, lower_clothes, dress, shoes, legs, arms, bag, carried, pose, other.

### 3.2 Step 2: find the part and crop to it

Why crop: the object is small, and searching the whole image for "white shoe" can match something white elsewhere.

**T2I-VeRW.** OWLv2 (`google/owlv2-base-patch16-ensemble`, an open-vocabulary detector) searches for the part, e.g. "windshield". The best part box is always kept; extra ones need a score above 0.10. Headlights, tail lights, mirrors and wheels can have up to 4 part boxes. `dashboard` and `interior` use the windshield crop. `body`, `other_lights` and `other` use the whole image.

**CUHK-PEDES.** The part box comes from a human-parsing mask: SCHP trained on LIP, 20 labels, computed for all 40,206 images.
- The box surrounds all pixels of the part's labels. `shoes` = Left-shoe + Right-shoe, `upper_clothes` = Upper-clothes + Coat + Dress + Jumpsuits + Scarf, and so on.
- Specks are ignored: blobs under 15 pixels, or under 10% of the largest blob.
- If the mask does not contain the part, OWLv2 searches for it (`part_from: "owl"`). For shoes this is the box around the two best detections.
- `person`, `bag`, `carried` and `other` use the whole image, because LIP has no such labels.
- `pose` phrases ("walking") are kept but get no boxes.

The crop is the part box plus a margin of 8% of its longer side.

### 3.3 Step 3: find the object inside the crop

OWLv2 searches the crop for the object text, and the `count` highest-scoring boxes are kept.
- There is **no score cutoff**. Correct boxes often score very low, so a cutoff would delete good ones.
- A box that overlaps an already chosen, better box by more than 50% is skipped, so that "2 shoes" does not become the same shoe twice. In crops the overlap is measured against the smaller box; in whole-image searches it is normal IoU.
- On T2I-VeRW, parts that come in pairs get one box per part instance. On CUHK-PEDES both shoes share one crop and the 2 best boxes are taken from it.

Boxes are converted back to full-image pixels.

### 3.4 Step 4: cross-image grounding

Each caption's phrases are also searched for in every other photo of the same identity, with the same steps.

Why: the own image always contains what its caption describes, so it can never provide an example of "this phrase is not visible here". A backpack is visible from behind but not from the front; the model needs examples of both.

T2I-VeRW: 51,345 (caption, image) pairs, train identities only. CUHK-PEDES: about 201,000 pairs, all identities, because there is no split yet.

### 3.5 File formats

JSON lines. Boxes are `[[x0, y0, x1, y1], score]` in original image pixels.

```
parsed_captions.jsonl
  VeRW:  {image, caption, parsed}
  PEDES: {image, id, caption_idx, caption, parsed}

grounding_annotations.jsonl            caption's phrases on its own image
  VeRW:  {image, id, split, caption, groundings}
  PEDES: {image, id, caption_idx, caption, groundings}

grounding_cross_shard<i>of<n>.jsonl    caption's phrases on another photo of the same identity
  VeRW:  {caption_image, image, id, groundings}
  PEDES: {caption_image, caption_idx, image, id, groundings}

groundings = [{part, text, object, count, part_boxes, boxes}, ...]
             PEDES also has part_from: mask | owl | image | none, and mask part boxes have score null
```

The `groundings` list has the same phrases in the same order in the own and cross files, so phrase i can be matched by position.

Folders: `/mnt/data/ishant/datasets/T2I-VeRW` and `/mnt/data/ishant/datasets/CUHK-PEDES`.

### 3.6 Known weaknesses of the data

- Every phrase gets boxes even if the object is not visible, so a box alone does not prove the object is there.
- The score is a weak signal for small objects. Visible shoes on CUHK-PEDES often score below 0.05.
- If only one shoe is visible, the second box is wrong.
- A wrong part crop gives a wrong value box. The SCHP masks are poor on some images.
- The LLM sometimes picks a wrong part or drops a phrase.

---

## 4. From grounding data to a training batch

### 4.1 Which images are in a batch

One batch has 80 images: P = 20 identities x K_img = 4 images. With 2 GPUs, each GPU gets 10 identities, and all 4 images of an identity are on the same GPU. (K_img here is images per identity, not the number of slots.)

Each epoch, every identity's images are shuffled and cut into groups of 4. Identities with fewer than 4 images are filled by repeating images. Left-over images are skipped in that epoch. This gives 100 steps per epoch on T2I-VeRW.

10,251 of the 10,264 train images are used; the other 13 have captions the LLM could not parse.

### 4.2 Image preparation

1. Resize to 224 x 224 (bicubic), without keeping the aspect ratio.
2. Pad 10 pixels on each side and crop a random 224 x 224 window.
3. Normalise with CLIP's mean and standard deviation.
4. With probability 0.5, erase a random rectangle covering 2% to 40% of the image.

There is no horizontal flip, because captions mention left and right.

### 4.3 Moving the boxes with the image

With original width W0, crop offset dx and pad = 10:

```
x_new = (x * 224 / W0 + pad - dx) / 224          (same for y with H0 and dy)
```

Boxes are then in 0-1 coordinates of the augmented image. At most 4 boxes are kept per (phrase, image) pair. Random erasing does not change the labels.

### 4.4 Finding the phrase in the caption's tokens

The phrase vector is built from the phrase's tokens inside the caption, so its position is needed. Caption and phrase are tokenised with CLIP's tokeniser:
1. If the phrase's tokens appear exactly in the caption, use that range.
2. Otherwise slide windows of length n to n + 4 tokens (n = phrase length) and take the one containing the largest share of the phrase's tokens, if that share is at least 50%.
3. Otherwise drop the phrase.

CLIP reads at most 77 tokens, so phrases past that limit are also dropped. On T2I-VeRW 3,148 of 98,227 phrases were dropped.

### 4.5 Labels for (phrase, image) pairs

For each phrase and each image of the **same identity** in the batch:

| Image | Condition | Label |
|---|---|---|
| own image | always | visible (1), with boxes |
| cross image | best box score >= 0.2 | visible (1), with boxes |
| cross image | best box score < 0.05 | absent (0), no boxes |
| cross image | in between | unknown: in no loss |

"Best box score" is the highest score among the phrase's value boxes on that image. The two cutoffs were chosen by looking at example sheets. A single cutoff does not work, because correct own-image boxes score below 0.1 in 27% of cases, while wrong matches reach about 0.35.

Images of other identities get no visibility label. They are only used as negatives in the phrase loss.

### 4.6 What the batch contains

```
image          [B, 3, 224, 224]
caption        [B, 77]         token ids
pid            [B]             identity label
phrase_cap     [J]             which caption each phrase came from
phrase_span    [J, 2]          token range (end exclusive)
pair_j, pair_n [P]             labelled (phrase, image) pairs, same identity only
pair_vis       [P]             1 visible, 0 absent
pair_boxes     [P, 4, 4]       normalised boxes (x0, y0, x1, y1)
pair_box_mask  [P, 4]          which of the 4 are real
```

(In this listing P is the number of labelled pairs.)

---

## 5. The model

### 5.1 Image side

**CLIP ViT-B/16** (OpenAI weights, fully fine-tuned) gives 1 + 14 x 14 tokens, each projected to 512 dimensions. Token 0 is the global vector g. The other 196 form a feature map F of shape [B, 512, 14, 14].

**Slot queries.** K = 8 learned vectors, each shifted by a term computed from the image:

```
q_k   = learned_query_k + MLP(g)
ref_k = sigmoid(learned_point_k)              starting (x, y) position, spread over the image
```

**Decoder: 3 layers.** Each layer does:
1. **Self-attention** between the 8 slots (8 heads), then residual + LayerNorm. Slots can coordinate what each one covers.
2. **Deformable cross-attention** to F, then residual + LayerNorm. Each slot reads F at 32 points only (8 heads x 4 points):
   ```
   offsets  = Linear(q_k)                      32 (dx, dy) values, in units of feature-map cells
   location = ref_k + offset / (14, 14)        in 0-1 coordinates
   weight   = softmax over the 4 points of each head of Linear(q_k)
   output   = Linear(concat over heads of  sum over points of  weight * bilinear_sample(F, location))
   ```
   Points and weights depend only on the slot, the values only on the image.
3. **Feed-forward** network (512 -> 2048 -> 512, GELU), then residual + LayerNorm.
4. **Reference update:** `ref_k = sigmoid(inverse_sigmoid(ref_k) + MLP(q_k))`. The new position is detached before it enters the next layer.

**Outputs**

```
s_k = normalise(Linear(q_k))        slot vector
v_k = sigmoid(MLP(q_k))             slot visibility: does this slot hold something really present?
```

### 5.2 Text side

```
tokens = CLIP text encoder(caption)                           [B, 77, 512]
t      = tokens at the end-of-text position
p_j    = normalise(Linear(mean of tokens over the phrase's range))
```

The linear layer starts as the identity, so phrases start as plain CLIP token averages. Tokens have already seen the words before them in the caption (CLIP's text encoder is causal), so a phrase vector also contains earlier context.

### 5.3 Phrase-to-image score

For phrase j and an image with slots s_k and visibilities v_k:

```
dot_k   = p_j . s_k
a_k     = softmax over k of (dot_k / 0.07)                    which slots answer this phrase
w_j     = sum_k a_k * v_k                                     is the phrase visible here? (0 to 1)
score_j = sum_k a_k * v_k * dot_k / (w_j + 1e-6)              how well does it match?
```

Over the whole caption:

```
S_phrase = sum_j w_j * score_j / (sum_j w_j + 1e-6)
S        = cos(t, g) + 0.5 * S_phrase
```

**Example with made-up numbers.** "Black backpack" puts a = 0.9 on slot 3.
- Back view, v_3 = 0.95: w is about 0.9 and the phrase counts almost fully.
- Front view, v_3 = 0.10: w is about 0.1 and the phrase hardly counts. The image is not punished because the backpack is out of view.

Added parameters: about 15 million, next to CLIP's 150 million.

---

## 6. The losses

```
L = L_sdm + L_id + L_phrase + L_box + L_ref + L_vis           (all weights are 1)
```

| Loss | Uses grounding | Trains |
|---|---|---|
| L_sdm | no | global vectors g and t |
| L_id | no | global vectors g and t |
| L_phrase | yes | phrase and slot vectors, visibility |
| L_box | yes | where slots sample |
| L_ref | yes | slot reference points |
| L_vis | yes | visibility, and which slot a phrase picks |

Vectors are gathered from both GPUs with gradients, so L_sdm and L_phrase compare against all 80 images.

### 6.1 L_sdm: global matching

Similarity Distribution Matching, from the IRRA paper. For each caption i, compare the predicted distribution over the N images with the ideal one:

```
P_in = softmax over n of (cos(t_i, g_n) / 0.02)
Q_in = 1 / (number of images of identity i)  if image n has the same identity, else 0
L    = mean_i  sum_n  P_in * log(P_in / (Q_in + 1e-8))
```

The same is done from image to text, and the two are added.

### 6.2 L_id: identity classification

One linear classifier, shared by both modalities, predicts the training identity from g and from t:

```
L_id = (cross_entropy(classifier(g)) + cross_entropy(classifier(t))) / 2
```

The classifier is not used at test time.

### 6.3 L_phrase: phrase contrastive loss

For phrase j, compare its score on all N images:

```
positives = same-identity images where the phrase is labelled visible
negatives = all images of other identities
ignored   = same-identity images labelled absent or unknown

L = -log( sum_positives exp(score / 0.02) / sum_(positives + negatives) exp(score / 0.02) )
```

averaged over phrases with at least one positive.

Why some are ignored: if a person's front view were a negative for "black backpack", the model would learn to push apart two photos of the same person.

Limitation: another identity who also has a black backpack is still treated as a negative.

### 6.4 L_box: look inside the box

Only for visible pairs. For each sampling point, compute a soft "inside the box" value with tau = 0.02:

```
inside = sigmoid((x - x0)/tau) * sigmoid((x1 - x)/tau) * sigmoid((y - y0)/tau) * sigmoid((y1 - y)/tau)
         (maximum over the phrase's boxes)

frac_k = mean over heads of  sum over points of  attention_weight * inside        (0 to 1)
L_box  = - sum_k a_k * log(frac_k + 1e-6)                                        averaged over pairs
```

The slot most responsible for the phrase gets the strongest push to sample inside the box. `a_k` is detached, so this loss changes where a slot looks, not which slot a phrase uses.

### 6.5 L_ref: move the reference point

Also only for visible pairs, with `a_k` detached:

```
L_ref = sum_k a_k * min over boxes of ( |ref_x - centre_x| + |ref_y - centre_y| )     averaged over pairs
```

L_box gives almost no gradient when all points are far outside the box. L_ref still pulls the slot towards it.

L_box and L_ref are averaged over all 3 decoder layers. This is needed because reference points are detached between layers: with the loss on the last layer only, the earlier position heads would get no gradient.

### 6.6 L_vis: visibility

Binary cross-entropy between w_j and the label, over all labelled same-identity pairs:

```
L_vis = BCE(w_j, 1 if visible, 0 if absent)
```

This needs absent examples. With only visible labels, the model could answer w = 1 everywhere and the visibility signal would be useless.

---

## 7. Optimisation

| Setting | Value |
|---|---|
| Optimiser | AdamW, betas 0.9 / 0.999, weight decay 4e-5 (none on biases, norms and other 1-D parameters) |
| Learning rate, CLIP | 1e-5 |
| Learning rate, new modules | 1e-4 |
| Learning rate, sampling offsets and reference points | 1e-5 (0.1x, as in Deformable DETR) |
| Schedule | 5 epochs linear warm-up from 0.1x, then cosine to 0 |
| Epochs | 100 (10,000 steps on T2I-VeRW) |
| Batch | 80 images, 2 GPUs (DDP) |
| Gradient clipping | 1.0 |
| Precision | bf16 |
| Dropout | 0 |
| Seed | 1 |
| Cost | about 31 minutes on 2 GPUs (AMD MI300X), 7.5 GB per GPU |

Run it:

```bash
cd /mnt/data/ishant/T2I-ReID
sbatch --job-name=t2i-slots --output=logs/slurm/%x_%j.log slurm/train_ddp.sh configs/slot_retrieval.yaml [key=value ...]
```

Logging goes to Weights & Biases, project `t2i-reid`.

**Training log, T2I-VeRW (job 7553)**

| Epoch | total | sdm | id | phrase | box | ref | vis | box mass inside | w visible / absent |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 29.31 | 14.40 | 7.52 | 1.53 | 4.85 | 0.449 | 0.550 | 0.248 | 0.744 / 0.738 |
| 10 | 16.88 | 5.90 | 6.87 | 0.66 | 2.83 | 0.307 | 0.320 | 0.299 | 0.870 / 0.461 |
| 50 | 8.81 | 2.24 | 3.37 | 0.25 | 2.42 | 0.298 | 0.234 | 0.322 | 0.903 / 0.289 |
| 100 | 6.87 | 1.66 | 2.23 | 0.21 | 2.29 | 0.299 | 0.195 | 0.327 | 0.919 / 0.266 |

- Visibility is learned: visible and absent phrases start equal and end at 0.92 and 0.27.
- Localisation is only partly learned: just 33% of the attention falls inside the boxes at the end.
- These are averages on training batches, not on the test set.

---

## 8. Evaluation

1. Encode each gallery image once: g, 8 slots, 8 visibilities. Stored in fp16 this is 9,232 bytes per image, against 1,024 for g alone.
2. Encode each caption: t and its phrase vectors. The phrases come from the LLM parse of the query caption. No boxes are used.
3. **Stage 1:** rank the whole gallery by cos(t, g).
4. **Stage 2:** re-rank the top 100 by S = cos(t, g) + 0.5 * S_phrase. The rest keep their stage-1 order.

The weight 0.5 is not used in training, so other values can be tried at evaluation.

Metrics: R1, R5, R10 (is a correct image in the top 1, 5, 10), mAP (average precision over all correct images) and mINP (how early the hardest correct image is found).

---

## 9. Results and open problems

### 9.1 T2I-VeRW test results

| Run | R1 | R5 | R10 | mAP | mINP |
|---|---|---|---|---|---|
| IRRA (from the T2I-VeRW paper) | 47.3 | - | - | 22.8 | - |
| PFCVR (from the T2I-VeRW paper) | 55.2 | - | - | 26.2 | - |
| Exp1: text predicts the sampling offsets | 35.83 | 60.29 | 69.48 | 25.36 | 9.07 |
| Exp2: patches attend to the caption, then predict offsets | 45.66 | 70.46 | 79.77 | 28.34 | 8.72 |
| Exp2 control: same network without the caption | 45.62 | 70.69 | 79.68 | 28.44 | 8.80 |
| Exp4: pseudo text | 38.78 | 69.01 | 79.50 | 20.83 | 3.51 |
| **Slot retrieval + grounding** | **39.01** | **64.74** | **74.89** | **30.40** | **14.61** |

Our rows are final-epoch values. Against the strongest earlier run (Exp2 control), slot retrieval gains 2.0 mAP and 5.8 mINP and loses 6.6 R1.

### 9.2 The same run over time

"Global" uses only cos(t, g); "re-ranked" adds the phrase score.

| Epoch | R1 global | R1 re-ranked | mAP global | mAP re-ranked | mINP global | mINP re-ranked |
|---|---|---|---|---|---|---|
| 10 | 38.76 | 39.53 | 22.69 | 22.82 | 4.84 | 4.65 |
| 20 | 43.01 | 43.03 | 25.58 | 25.22 | 6.23 | 5.83 |
| 30 | 45.71 | 45.71 | 27.72 | 27.26 | 7.74 | 7.08 |
| 40 | 43.69 | 45.78 | 28.70 | 28.46 | 9.51 | 8.73 |
| 50 | 42.85 | 44.30 | 29.56 | 29.50 | 11.67 | 10.69 |
| 60 | 39.12 | 44.12 | 30.13 | 30.60 | 13.40 | 12.27 |
| 70 | 37.13 | 42.39 | 29.79 | 30.58 | 14.49 | 13.28 |
| 80 | 34.56 | 40.17 | 29.49 | 30.57 | 15.43 | 14.29 |
| 90 | 32.88 | 39.08 | 29.10 | 30.37 | 15.73 | 14.57 |
| 100 | 32.88 | 39.01 | 29.13 | 30.40 | 15.80 | 14.61 |

- R1 peaks around epochs 30 to 40 and then falls, while mINP keeps rising and mAP levels off at about 30.5 from epoch 60.
- Re-ranking helps R1 mainly late in training, where the global match has got worse. At its best epoch it adds almost nothing.
- Re-ranking slightly lowers mINP at every epoch.

### 9.3 Tuning round 1: why does R1 fall?

Measured on 20% of the train identities held out (359 ids, 2,077 images), **not comparable with the test table**.

| Run | Final R1 | Peak R1 (epoch) | Final mAP | Final mINP |
|---|---|---|---|---|
| base: 20 ids x 4 images | 49.54 | 56.76 (40) | 37.80 | 19.32 |
| 40 ids x 2 images | 55.80 | 58.83 (50) | 38.36 | 16.70 |
| CLIP learning rate 5e-6 | 54.60 | 57.63 (40) | 38.03 | 17.03 |
| random batches | 57.49 | 60.91 (50) | 36.56 | 13.67 |

Fewer images per identity keeps R1 higher, so the 4-images-per-identity batches are a likely cause of the R1 drop. One seed per run. No later round has been run, and the best setting has not been retrained on the full train split.

**Not yet known**
- How much the grounding itself helps. There is no run of the same model without the grounding losses (L_phrase's visibility mask, L_box, L_ref, L_vis). The comparison in 9.1 is against different architectures.

### 9.4 What must change before training on CUHK-PEDES

1. **Two captions per image.** The loader stores one caption per image (`self.own[r['image']] = r`), so it would silently keep only the last one. Keys must become (image, caption_idx), also for the cross file.
2. **Pose phrases have no boxes.** Their best score defaults to 0, which is below 0.05, so they would be labelled absent on every cross image. They must be left out of the pairs.
3. **Image shape.** Person ReID normally uses 384 x 128. `load_clip` and `_visual_tokens` assume a square patch grid and must support a rectangular one.
4. **Batch composition.** Most people have 2 to 4 images, so 4 per identity would often repeat a photo. 2 per identity fits better.
5. **Split.** The standard split (11,003 / 1,000 / 1,000 identities) is needed. It is distributed as `reid_raw.json`; `caption_all.json` has no split field, and cutting by id range does not reproduce the published image counts. The cross file must then be filtered to train identities.
6. **Paths and dataset class.** The code cuts image keys at `T2I-VeRW/`, and PEDES images are under `imgs/`.
7. **Absent labels.** See below.

**Open decision: how to label cross images on CUHK-PEDES.** No box is removed from the data for a low score. L_vis still needs some pairs labelled absent. The T2I-VeRW cutoffs (0.05 and 0.2) do not transfer well: in the first 10-image sample, about 25 of 35 shoe phrases on cross images scored below 0.05, often with the shoes in plain view. Options:
- **Cutoffs per part** (shoes, clothes, bag, ...), chosen from example sheets as for T2I-VeRW. Recommended. Costs one round of looking at examples.
- **The same two cutoffs for all parts.** No extra work, but many visible shoes would be labelled absent.
- **Own-image labels only** (`absent_below: null`). No wrong absent labels, but no absent labels at all, so visibility cannot be learned.

---

# Appendix: source code

Copied on 15 Dec 2026 from the files named in each heading.

## A1. `/mnt/data/ishant/T2I-ReID/configs/slot_retrieval.yaml`

````yaml
# Visibility-aware deformable slot retrieval (train_slots.py, model/slot_retrieval.py). DDP on 2 GPUs:
#   torchrun --nproc_per_node 2 train_slots.py --config configs/slot_retrieval.yaml [key=value ...]
# Optimiser, schedule, augmentation and eval cadence copied from exp4_pseudo_text (the last T2I-ReID run).

experiment: slot_retrieval
seed: 1
device: cuda
output_dir: /mnt/data/ishant/T2I-ReID/logs/slot_retrieval
resume: true

model:
  name: clip_vitb_16
  clip_ckpt: null                 # null = OpenAI ViT-B/16; or a CLIP checkpoint path, e.g. /mnt/data/ishant/pretrained_weights/clip_ViT-B-8.pt
  embed_dim: 512
  num_slots: 8                    # K
  num_layers: 3                   # L
  num_heads: 8                    # deformable heads
  num_points: 4                   # M, per head per level
  multi_scale: false              # add an intermediate CLIP layer as a second level
  mid_layer: 8
  dropout: 0.0

grounding:
  own_file: grounding_annotations.jsonl
  cross_glob: grounding_cross_shard*of*.jsonl
  # Cross-image (phrase, other photo of the same id) labels from the best OWLv2 value-box score, picked by Ishant from
  # datasets/T2I-VeRW/cutoff_examples (7 Dec 2026): < absent_below = absent, >= visible_from = visible with box, in
  # between = unknown (skipped). absent_below null = no cross labels (own-image labels only).
  absent_below: 0.05
  visible_from: 0.2

data:
  root: /mnt/data/ishant/datasets/T2I-VeRW
  ann_file: annotations/reid_with_mask_prompt_and_boxes_filepath_prefixid_idsplit_70_30.json
  test_split: val
  image_size: [224, 224]
  holdout_frac: 0                 # >0: hold out this fraction of train ids as the evaluation set (hyperparameter search)
  holdout_seed: 0
  sampler: pk                     # pk (P ids x K images) | random (plain shuffled batches of P*K)
  P: 20                           # identities per global batch
  K: 4                            # images per identity -> global batch 80 (40 per GPU on 2 GPUs)
  test_batch_size: 256
  num_workers: 12
  aug:
    pad_crop: 10
    random_erasing: 0.5           # no horizontal flip: captions name sides

loss:
  temperature: 0.02               # SDM
  sdm_weight: 1.0
  id_weight: 1.0
  tau_a: 0.07                     # phrase -> slot soft assignment
  lam: 0.5                        # S = cos(t, g) + lam * S_phrase
  phrase_temperature: 0.02
  phrase_weight: 1.0
  box_tau: 0.02                   # soft inside-box membership, normalised image coordinates
  box_weight: 1.0
  ref_weight: 1.0
  vis_weight: 1.0
  deep_supervision: true          # box + ref losses on every decoder layer (Deformable DETR aux losses; without them
                                  # the refinement heads of all but the last layer get no gradient, since refs are detached)

optim:
  lr: 1.0e-5
  head_lr: 1.0e-4
  offset_lr_mult: 0.1             # sampling offsets + reference points (Deformable DETR)
  weight_decay: 4.0e-5
  betas: [0.9, 0.999]
  grad_clip: 1.0
  epochs: 100
  warmup_epochs: 5
  warmup_factor: 0.1
  amp: bf16

eval:
  top_n: 100                      # stage-1 candidates re-ranked by S
  lam_sweep: [0.25, 1.0, 2.0, 4.0]  # extra lambdas reported at every eval (lambda is not used in training)

save:
  weights: true                   # model_best.pth / model_final.pth
  resume: true                    # checkpoint_latest.pth after every epoch

log:
  every: 10
  eval_every: 10
  max_iters_per_epoch: null

wandb:
  enabled: true
  project: t2i-reid
  name: null
  tags: [slot_retrieval, clip_vitb_16]
  mode: online
````

## A2. `/mnt/data/ishant/T2I-ReID/model/slot_retrieval.py`

````python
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
        grid = x.shape[-1]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1) + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x).permute(1, 0, 2)
        mid = None
        for i, blk in enumerate(v.transformer.resblocks):
            x = blk(x)
            if self.multi_scale and i + 1 == self.mid_layer:
                mid = x.permute(1, 0, 2)
        x = v.ln_post(x.permute(1, 0, 2)) @ v.proj                         # [B, 1 + grid^2, D]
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
````

## A3. `/mnt/data/ishant/T2I-ReID/loss/slot_losses.py`

````python
"""Losses of the slot-retrieval model (plain module, not nbdev-generated). Grounding labels are used only here."""

import torch
import torch.nn.functional as F

__all__ = ['sdm_rect', 'partial_positive_phrase_loss', 'box_losses', 'visibility_loss']


def sdm_rect(sim, row_pids, col_pids, temperature=0.02, eps=1e-8):
    """One direction of SDM (IRRA) for rectangular sim [R, C]: KL(softmax(sim / T) || uniform over same-pid columns).
    sdm_loss_from_sim(S, pids) == sdm_rect(S, p, p) + sdm_rect(S.t(), p, p)."""
    labels = (row_pids[:, None] == col_pids[None, :]).float()
    target = labels / labels.sum(1, keepdim=True)
    logits = sim.float() / temperature
    return (logits.softmax(1) * (logits.log_softmax(1) - torch.log(target + eps))).sum(1).mean()


def partial_positive_phrase_loss(score, phrase_pid, image_pid, pos_mask, temperature=0.02):
    """score [J, N] phrase scores against every (gathered) image. Positives: same-id images where the phrase is
    visible (pos_mask). Same-id images not marked visible (absent or unknown) are ignored. Other ids: negatives.
    Multi-positive InfoNCE: -log(sum_pos exp / sum_(pos+neg) exp), averaged over phrases with >= 1 positive."""
    same = phrase_pid[:, None] == image_pid[None, :]
    keep = pos_mask | ~same
    logits = (score.float() / temperature).masked_fill(~keep, float('-inf'))
    pos_logits = logits.masked_fill(~pos_mask, float('-inf'))
    valid = pos_mask.any(1)
    if not valid.any():
        return score.sum() * 0
    loss = torch.logsumexp(logits[valid], 1) - torch.logsumexp(pos_logits[valid], 1)
    return loss.mean()


def soft_inside(points, boxes, box_mask, tau):
    """points [..., 2]; boxes [P, B, 4]; box_mask [P, B] -> soft membership of each point in the union of the pair's
    boxes: max over boxes of sigma((x-x1)/tau) sigma((x2-x)/tau) sigma((y-y1)/tau) sigma((y2-y)/tau).
    points leading dim must be P."""
    P = boxes.shape[0]
    extra = points.dim() - 2                                           # dims between P and xy
    x, y = points[..., 0].unsqueeze(-1), points[..., 1].unsqueeze(-1)   # [P, ..., 1]
    bx = boxes.view(P, *([1] * extra), boxes.shape[1], 4)
    m = (torch.sigmoid((x - bx[..., 0]) / tau) * torch.sigmoid((bx[..., 2] - x) / tau) *
         torch.sigmoid((y - bx[..., 1]) / tau) * torch.sigmoid((bx[..., 3] - y) / tau))
    m = m.masked_fill(~box_mask.view(P, *([1] * extra), -1), 0)
    return m.max(-1).values


def box_losses(a, locations, weights, refs, boxes, box_mask, tau=0.02, eps=1e-6):
    """Visible (phrase, image) pairs with boxes.
    a [P, K] phrase->slot assignment (detached by the caller); locations [P, K, H, L, M, 2], weights [P, K, H, L, M]
    of the pair's image (one decoder layer); refs [P, K, 2] refined reference points of that layer.
    L_box = -sum_k a_k log(mean_h sum_(l,m) w * inside(point) + eps); L_ref = sum_k a_k * min_box |ref_k - centre|_1."""
    inside = soft_inside(locations.float(), boxes, box_mask, tau)          # [P, K, H, L, M]
    frac = (weights.float() * inside).sum((-1, -2)).mean(-1)                  # [P, K], in [0, 1]
    l_box = -(a * torch.log(frac + eps)).sum(-1).mean()
    centres = (boxes[..., :2] + boxes[..., 2:]) / 2                         # [P, B, 2]
    dist = (refs.float()[:, :, None] - centres[:, None]).abs().sum(-1)      # [P, K, B]
    dist = dist.masked_fill(~box_mask[:, None], float('inf')).min(-1).values
    l_ref = (a * dist).sum(-1).mean()
    return l_box, l_ref, (a * frac).sum(-1).mean().detach()


def visibility_loss(w, label, eps=1e-6):
    """BCE between w_j (phrase visibility confidence for an image) and the grounding label."""
    return F.binary_cross_entropy(w.float().clamp(eps, 1 - eps), label.float())
````

## A4. `/mnt/data/ishant/T2I-ReID/data/grounding.py`

````python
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
                 absent_below=None, visible_from=None, load_cross=True):
        root = Path(root)
        self.own, self.phrases, self.stats = {}, {}, defaultdict(int)
        for line in open(root / own_file):
            r = json.loads(line)
            self.own[r['image']] = r
            ids = tokenize(r['caption'])
            ph = []
            for d, g in enumerate(r['groundings']):
                span = find_span(ids, g['text'])
                self.stats['phrases'] += 1
                if span is None:
                    self.stats['dropped_no_span'] += 1
                    continue
                ph.append({'detail': d, 'span': span, 'text': g['text'], 'boxes': [b for b, _ in g['boxes']]})
            self.phrases[r['image']] = ph
        self.absent_below, self.visible_from = absent_below, visible_from
        self.cross = {}
        if load_cross:
            files = sorted(glob.glob(str(root / cross_glob)))
            for f in files:
                for line in open(f):
                    r = json.loads(line)
                    self.cross[(r['caption_image'], r['image'])] = r['groundings']
            self.stats['cross_pairs'] = len(self.cross)

    def label(self, cap_image, detail, image):
        """(visible, boxes) for detail `detail` of cap_image's caption on `image`; None when unknown."""
        if image == cap_image:
            return 1, [b for b, _ in self.own[cap_image]['groundings'][detail]['boxes']]
        G = self.cross.get((cap_image, image))
        if G is None or self.absent_below is None:
            return None
        sc = best_score(G[detail])
        if sc < self.absent_below:
            return 0, []
        if sc >= self.visible_from:
            return 1, [b for b, _ in G[detail]['boxes']]
        return None


class SlotTrainDataset(Dataset):
    """Train images (those with parsed captions) -> image (augmented), caption tokens, pid, and the affine map from
    original-pixel boxes to normalised [0, 1] coordinates of the augmented image."""

    def __init__(self, samples, index, image_size=(224, 224), pad_crop=10, random_erasing=0.5):
        # samples: [(label, path, caption)] from T2IReIDDataset.train, restricted to images with grounding
        self.samples, self.index = samples, index
        self.size, self.pad = tuple(image_size), pad_crop
        self.norm = T.Normalize(CLIP_MEAN, CLIP_STD)
        self.erase = T.RandomErasing(p=random_erasing, scale=(0.02, 0.4), value=0) if random_erasing else None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        pid, path, caption = self.samples[i]
        img = Image.open(path).convert('RGB')
        W0, H0 = img.size
        h, w = self.size
        x = TF.to_tensor(TF.resize(img, [h, w], interpolation=T.InterpolationMode.BICUBIC))
        dx = dy = 0
        if self.pad:
            x = TF.pad(x, [self.pad] * 4)
            dy, dx = random.randint(0, 2 * self.pad), random.randint(0, 2 * self.pad)
            x = x[:, dy:dy + h, dx:dx + w]
        x = self.norm(x)
        if self.erase is not None:
            x = self.erase(x)
        # original pixel x -> normalised: (x * w / W0 + pad - dx) / w
        aff = torch.tensor([w / W0 / w, h / H0 / h, (self.pad - dx) / w, (self.pad - dy) / h])
        key = path.split('T2I-VeRW/')[-1]
        return {'pid': pid, 'image': x, 'caption': torch.tensor(tokenize(caption) + [0] * (CTX - len(tokenize(caption)))),
                'key': key, 'aff': aff}


def _norm_boxes(boxes, aff):
    sx, sy, ox, oy = aff.tolist()
    out = []
    for x0, y0, x1, y1 in boxes[:MAX_BOXES]:
        out.append([x0 * sx + ox, y0 * sy + oy, x1 * sx + ox, y1 * sy + oy])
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
            for n, (key_n, it_n) in enumerate(zip(keys, items)):
                if it_n['pid'] != items[b]['pid']:
                    continue
                lab = index.label(key, ph['detail'], key_n)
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
        # records: [(pid, caption, image_key)]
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
````

## A5. `/mnt/data/ishant/T2I-ReID/train_slots.py`

````python
"""Visibility-aware deformable slot retrieval on T2I-VeRW, single GPU or DDP (torchrun), logging to Weights & Biases.

    torchrun --nproc_per_node 2 train_slots.py --config configs/slot_retrieval.yaml [key=value ...]

Reuses train.py's config loading, optimiser schedule, checkpointing and metrics. Gallery features (g, slots s_k,
visibility v_k) never see text; they are cached in fp16 at evaluation. Retrieval: stage 1 ranks the gallery by
cos(t, g); stage 2 re-ranks the top N with S = cos(t, g) + lambda * S_phrase.
"""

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
from t2i_reid.data import T2IVeRW, ImageDataset, build_transform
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
    grid = cfg.data.image_size[0] // patch
    pe = v.positional_embedding.data
    old = int(math.sqrt(pe.shape[0] - 1))
    if old != grid:
        cls, pos = pe[:1], pe[1:].reshape(1, old, old, -1).permute(0, 3, 1, 2)
        pos = F.interpolate(pos.float(), size=(grid, grid), mode='bicubic', align_corners=False)
        v.positional_embedding = torch.nn.Parameter(torch.cat([cls, pos.permute(0, 2, 3, 1).reshape(grid * grid, -1).to(pe.dtype)]))
        logger.info(f'Resized CLIP positional embedding {old}x{old} -> {grid}x{grid}')
    return model.to(device)


def build_optimizer(cfg, model):
    """AdamW: CLIP backbone at optim.lr, new modules at optim.head_lr, and the deformable sampling offsets and
    reference-point parameters at head_lr * optim.offset_lr_mult (Deformable DETR uses 0.1). No weight decay on
    1-D params."""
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

def test_records(cfg, holdout=None):
    """(pid, caption, image key) for every evaluation query: the test split, or the held-out train ids."""
    recs = json.load(open(os.path.join(cfg.data.root, cfg.data.ann_file)))
    if holdout is not None:
        return [(r['id'], c, r['file_path']) for r in recs if r['split'] == 'train' and r['id'] in holdout for c in r['captions']]
    return [(r['id'], c, r['file_path']) for r in recs if r['split'] == cfg.data.test_split for c in r['captions']]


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
    dataset = T2IVeRW(root=cfg.data.root, ann_file=cfg.data.ann_file, test_split=cfg.data.test_split)
    gcfg = cfg.grounding
    index = GroundingIndex(cfg.data.root, gcfg.own_file, gcfg.cross_glob, gcfg.absent_below, gcfg.visible_from,
                           load_cross=gcfg.absent_below is not None)
    key = lambda path: path.split('T2I-VeRW/')[-1]
    train_samples = [s for s in dataset.train if key(s[1]) in index.own]           # drops captions Qwen couldn't parse
    held = holdout_ids(cfg)
    if held is not None:                                                            # validation = held-out train ids
        recs = {r['file_path']: r['id'] for r in json.load(open(os.path.join(cfg.data.root, cfg.data.ann_file)))}
        train_samples = [s for s in train_samples if recs[key(s[1])] not in held]
        eval_gallery = [(pid, str(dataset.root / fp)) for fp, pid in recs.items() if pid in held]
    else:
        eval_gallery = dataset.gallery
    if main_proc:
        logger.info(repr(dataset))
        if held is not None:
            logger.info(f'Validation on {len(held)} held-out train ids: {len(eval_gallery)} gallery images, '
                        f'{len(test_records(cfg, held))} queries; training on {len(train_samples)} images')
        logger.info(f'Grounding: {dict(index.stats)}; train images with grounding {len(train_samples)} '
                    f'(dropped {len(dataset.train) - len(train_samples)})')
    if cfg.data.get('sampler', 'pk') == 'random':
        sampler = RandomBatchSampler(len(train_samples), cfg.data.P * cfg.data.K, rank, world, cfg.seed)
    else:
        sampler = PKBatchSampler([s[0] for s in train_samples], cfg.data.P, cfg.data.K, rank, world, cfg.seed)
    common = dict(num_workers=cfg.data.num_workers, pin_memory=True, persistent_workers=cfg.data.num_workers > 0)
    train_loader = DataLoader(SlotTrainDataset(train_samples, index, cfg.data.image_size, cfg.data.aug.pad_crop,
                                               cfg.data.aug.random_erasing),
                              batch_sampler=sampler, collate_fn=partial(collate_slot_batch, index=index), **common)
    if main_proc:
        query_loader = DataLoader(SlotTestQueries(test_records(cfg, held), index), batch_size=cfg.data.test_batch_size,
                                  collate_fn=collate_queries, **common)
        gallery_loader = DataLoader(ImageDataset(eval_gallery, build_transform(tuple(cfg.data.image_size))),
                                    batch_size=cfg.data.test_batch_size, **common)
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
                  train_images=len(train_samples), grounding_stats=dict(index.stats))
        wandb.init(project=cfg.wandb.project, name=cfg.wandb.name or os.path.basename(os.path.normpath(cfg.output_dir)),
                   config=rc, tags=list(cfg.wandb.tags), mode=cfg.wandb.mode, dir=cfg.output_dir, id=wandb_run_id, resume='allow')
        wandb_run_id = wandb.run.id
        wandb.run.summary['paper/IRRA_mAP'], wandb.run.summary['paper/PFCVR_mAP'] = 22.8, 26.2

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
                if metrics['mAP'] > best['mAP']:
                    best = {**metrics, 'epoch': epoch}
                    if save_weights:
                        torch.save(raw.state_dict(), os.path.join(cfg.output_dir, 'model_best.pth'))
                    logger.info(f"New best mAP {metrics['mAP']:.2f} at epoch {epoch}" + (' -> model_best.pth' if save_weights else ''))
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
````

## A6. `/mnt/data/ishant/datasets/CUHK-PEDES/parse_captions.py`

````python
"""Step 1 (as T2I-VeRW/parse_all.py, with person parts): Qwen3-4B turns each caption into {part: [[text, object, count], ...]}.
Every image has 2+ captions, so there is one JSON line per caption: {image, id, caption_idx, caption, parsed}.
Finished captions are skipped on restart; --sample N does the first N images of the seed-0 sample used for the SCHP pilots."""
import argparse, json, os, random, re, time, torch

ROOT = '/mnt/data/ishant/datasets/CUHK-PEDES'
KEYS = ['person', 'hair', 'face', 'hat', 'upper_clothes', 'lower_clothes', 'dress', 'shoes', 'legs', 'arms', 'bag', 'carried', 'pose', 'other']
SYS = f"""You split a description of a person into JSON: part -> list of details. Each detail is [text, object, count].

Allowed parts (use only these, and only the ones the text mentions): {', '.join(KEYS)}

text: the detail copied from the description. Do not add, guess or drop anything. State every detail once. If a part has a separate object on it, give the object its own detail ("blue shirt with a white logo" is two details).
object: what to look for in the image, as a short singular phrase with its colour and shape, without numbers or location words. If the detail only describes the part itself, name the part ("short black hair", "white sneaker").
count: how many of that object the text mentions. "three stripes" is 3; "a pair of shoes", "shoes", "socks", "gloves" and "both arms" are 2; another plural without a number is 2; otherwise 1. One garment or one pair of glasses is 1, even if its name is plural ("pants", "a pair of shorts", "jeans", "glasses").

Where details go:
- "person" always holds who the person is (man, woman, age, build), and nothing else.
- "upper_clothes" includes shirts, jackets, coats, sweaters, scarves and ties, and any logo, print or stripe on them. "lower_clothes" includes pants, shorts, jeans and skirts, and belts. "dress" is for dresses and one-piece outfits.
- "face" includes glasses, beards and masks. "hat" includes caps, hoods and other headwear.
- "legs" includes socks, stockings and bare legs. "arms" includes gloves, watches, bracelets and bare arms.
- "bag" is for backpacks, handbags and any other bag. "carried" is for other things the person holds, carries or rides (phone, umbrella, bicycle).
- "pose" is for what the person is doing and which way they face (walking, facing left, head down).
- Use "other" for the background, other people, and anything that fits no part.
Output only the JSON."""
EX_IN = ("The young woman with long brown hair is walking away from the camera. She is wearing glasses, a red jacket with two white stripes on the sleeves, "
         "a pair of blue jeans and black boots, and has a brown leather bag on her shoulder and a phone in her hand.")
EX_OUT = json.dumps({"person": [["young woman", "young woman", 1]], "hair": [["long brown hair", "long brown hair", 1]],
    "pose": [["walking away from the camera", "person walking away", 1]], "face": [["glasses", "glasses", 1]],
    "upper_clothes": [["red jacket", "red jacket", 1], ["two white stripes on the sleeves", "white stripe", 2]],
    "lower_clothes": [["a pair of blue jeans", "blue jeans", 1]], "shoes": [["black boots", "black boot", 2]],
    "bag": [["brown leather bag on her shoulder", "brown leather bag", 1]], "carried": [["a phone in her hand", "phone", 1]]})

# these objects always belong to their own part
FIX = [(r'\b(shoe|sneaker|boot|sandal|slipper|loafer|flip.?flop)s?$', 'shoes'), (r'(backpack|purse|handbag|\bbag|knapsack|rucksack|satchel|suitcase)s?$', 'bag'),
       (r'\b(pants|shorts|jeans|trousers|slacks|capris|khakis|skirt|belt)$', 'lower_clothes'), (r'\b(sun)?glasses$', 'face')]
ONE = r'\b(pants|shorts|jeans|trousers|slacks|capris|khakis|leggings|tights|(sun)?glasses)$'     # plural name, one object

def check(s):
    """Parsed dict, or None if the output is not what we asked for."""
    try: p = json.loads(re.sub(r'^```(json)?|```$', '', s.strip()).strip())
    except Exception: return None
    out = {}
    if not isinstance(p, dict): return None
    for k, v in p.items():
        if not isinstance(v, list): return None
        for d in v:
            if not (isinstance(d, list) and len(d) == 3 and isinstance(d[0], str) and isinstance(d[1], str)): return None
            try: c = max(1, min(10, int(d[2])))
            except Exception: return None
            o = d[1].lower().strip()
            key = k if k in KEYS else 'other'
            if key not in ('pose', 'other'): key = next((f for r, f in FIX if re.search(r, o)), key)
            out.setdefault(key, []).append([d[0], d[1], 1 if re.search(ONE, o) else c])
    return out or None

def select(sample):
    """Annotations of all images, or of the first `sample` images of the seed-0 sample."""
    data = json.load(open(f'{ROOT}/caption_all.json'))
    if not sample: return data
    want = set(random.Random(0).sample([x['file_path'] for x in data], sample))
    return [x for x in data if x['file_path'] in want]

if __name__ == '__main__':
    from transformers import AutoTokenizer, AutoModelForCausalLM
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=f'{ROOT}/parsed_captions.jsonl')
    ap.add_argument('--batch', type=int, default=128); ap.add_argument('--sample', type=int, default=0); a = ap.parse_args()
    caps_all = [(x['file_path'], x['id'], i, c) for x in select(a.sample) for i, c in enumerate(x['captions'])]
    done = {(r['image'], r['caption_idx']) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
    todo = sorted((x for x in caps_all if (x[0], x[2]) not in done), key=lambda x: len(x[3]))     # similar lengths together
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    M = 'Qwen/Qwen3-4B-Instruct-2507'
    tok = AutoTokenizer.from_pretrained(M, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).eval().to(dev)
    def gen(caps, **kw):
        t = [tok.apply_chat_template([{'role':'system','content':SYS},{'role':'user','content':EX_IN},{'role':'assistant','content':EX_OUT},{'role':'user','content':c}],
                                     add_generation_prompt=True, tokenize=False) for c in caps]
        x = tok(t, return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
        with torch.inference_mode(): y = model.generate(**x, max_new_tokens=900, **kw)
        return tok.batch_decode(y[:, x['input_ids'].shape[1]:], skip_special_tokens=True)
    greedy = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    t0, bad = time.time(), 0; print(f'{len(done)} done, {len(todo)} captions to do on {dev}', flush=True)
    with open(a.out, 'a') as f:
        for i in range(0, len(todo), a.batch):
            b = todo[i:i+a.batch]; caps = [x[3] for x in b]; res = [check(s) for s in gen(caps, **greedy)]
            for j, r in enumerate(res):
                for _ in range(3):                                     # rare bad JSON: try again with a little randomness
                    if res[j]: break
                    res[j] = check(gen([caps[j]], do_sample=True, temperature=.5)[0])
                bad += res[j] is None
                n, pid, ci, c = b[j]
                f.write(json.dumps({'image': n, 'id': pid, 'caption_idx': ci, 'caption': c, 'parsed': res[j]}, ensure_ascii=False) + '\n')
            f.flush(); print(f'{i+len(b)}/{len(todo)}  {time.time()-t0:.0f}s  unparsed {bad}', flush=True)
````

## A7. `/mnt/data/ishant/datasets/CUHK-PEDES/ground_captions.py`

````python
"""Steps 2-3 (as T2I-VeRW/ground_all.py and ground_cross.py): crop to each part, then keep the `count` best OWLv2 boxes for each object in the crop,
with no score cutoff anywhere.  The one change: the part crop comes from the SCHP-LIP mask.  OWLv2 looks for the part, as for T2I-VeRW, only if the mask has none.
    own image (default):  grounding_annotations.jsonl          {image, id, caption_idx, caption, groundings}
    --cross:              grounding_cross_shard<i>of<n>.jsonl  {caption_image, caption_idx, image, id, groundings}, every OTHER image of the same person
Each grounding: part, text, object, count, part_from (mask / owl / image / none), part_boxes, boxes.  Boxes are [[x0, y0, x1, y1], score] in image pixels;
mask part boxes have score null.  "pose" details are kept without boxes.  Finished pairs are skipped on restart."""
import argparse, collections, glob, json, os, sys, time
import numpy as np, torch
from PIL import Image
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset
sys.path.append('/mnt/data/ishant/datasets/T2I-VeRW')
from ground_all import Owl, pick, rnd                          # the same OWLv2 steps
from parse_captions import ROOT, select
from parse_schp import SETS

MASKS, LIP = f'{ROOT}/parsing_schp_lip', SETS['lip']['labels']
PART = {'hair': 'hair', 'face': 'face', 'hat': 'hat', 'upper_clothes': 'shirt', 'lower_clothes': 'pants', 'dress': 'dress', 'shoes': 'shoe',
        'legs': 'leg', 'arms': 'arm'}                          # OWLv2 query if the mask has no such part.  person, bag, carried, other: whole image
REGION = {'hair': ['Hair'], 'face': ['Face', 'Sunglasses'], 'hat': ['Hat'], 'upper_clothes': ['Upper-clothes', 'Coat', 'Dress', 'Jumpsuits', 'Scarf'],
          'lower_clothes': ['Pants', 'Skirt', 'Dress', 'Jumpsuits'], 'dress': ['Dress', 'Jumpsuits', 'Upper-clothes', 'Coat', 'Skirt'],
          'shoes': ['Left-shoe', 'Right-shoe'], 'legs': ['Left-leg', 'Right-leg', 'Socks'], 'arms': ['Left-arm', 'Right-arm', 'Glove']}
REGION = {k: [LIP.index(x) for x in v] for k, v in REGION.items()}
NO_CUT = -.5                                                   # pick() marks overlapping boxes -1; any real score passes

def mask_box(lab, part):
    """One box around all of the part (both shoes, both arms), ignoring specks: blobs under 15 pixels or under 10% of the largest blob.  None if absent."""
    cc, n = ndimage.label(np.isin(lab, REGION[part]), np.ones((3, 3)))
    if not n: return None
    size = np.bincount(cc.ravel())[1:]; keep = np.flatnonzero((size >= 15) & (size >= .1 * size.max())) + 1
    if not len(keep): return None
    y, x = np.nonzero(np.isin(cc, keep)); return [float(x.min()), float(y.min()), float(x.max() + 1), float(y.max() + 1)], None

def owl_box(r, part):
    """Same from OWLv2: the best box, or for shoes the box around the two best."""
    b = pick(*r, 2 if part == 'shoes' else 1, NO_CUT); z = list(zip(*[x for x, _ in b]))
    return [min(z[0]), min(z[1]), max(z[2]), max(z[3])], b[0][1]

class Pairs(Dataset):
    def __init__(s, pairs): s.p = pairs
    def __len__(s): return len(s.p)
    def __getitem__(s, i):
        n = s.p[i][2]
        return s.p[i], torch.from_numpy(np.array(Image.open(f'{ROOT}/imgs/{n}').convert('RGB'))).permute(2, 0, 1), np.array(Image.open(f'{MASKS}/{os.path.splitext(n)[0]}.png'))

def rnd_part(bs): return [[[round(v, 1) for v in b], None if s is None else round(s, 4)] for b, s in bs]

def ground(owl, batch, parsed):
    # 1) full image: details searched in the whole image, and parts the mask does not have
    masks, Q = [], []
    for key, im, lab in batch:
        p = parsed[key[:2]]; mb = {k: mask_box(lab, k) for k in p if k in PART}; q = []
        for k, ds in p.items():
            if k in PART: q += [] if mb[k] else [PART[k]]
            elif k != 'pose': q += [d[1] for d in ds]
        masks.append(mb); Q.append(list(dict.fromkeys(q)) or ['person'])
    full = owl([im for _, im, _ in batch], Q); out, crops, cq, back = [], [], [], []
    for (key, im, _), mb, q, r in zip(batch, masks, Q, full):
        r = dict(zip(q, r)); G = []; H, W = im.shape[1:]
        for k, ds in parsed[key[:2]].items():
            if k not in PART:
                for t, o, c in ds:
                    G.append(dict(part=k, text=t, object=o, count=c, part_from='none' if k == 'pose' else 'image', part_boxes=[], boxes=[] if k == 'pose' else rnd(pick(*r[o], c, NO_CUT))))
                continue
            part = mb[k] or owl_box(r[PART[k]], k)
            for t, o, c in ds: G.append(dict(part=k, text=t, object=o, count=c, part_from='mask' if mb[k] else 'owl', part_boxes=rnd_part([part]), boxes=[]))
            a, b, x, y = part[0]; e = .08*max(x-a, y-b); a, b, x, y = int(max(0,a-e)), int(max(0,b-e)), int(min(W,x+e)), int(min(H,y+e))
            crops.append(im[:, b:max(y,b+1), a:max(x,a+1)]); cq.append([d[1] for d in ds]); back.append((G[-len(ds):], a, b))
        out.append((key, G))
    # 2) part crops: the `count` best boxes for each detail
    for (gs, a, b), r in zip(back, owl(crops, cq)):
        for g, (bx, sc) in zip(gs, r): g['boxes'] += rnd(pick(bx, sc, g['count'], NO_CUT, ios=True), a, b)
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--cross', action='store_true'); ap.add_argument('--sample', type=int, default=0)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--workers', type=int, default=12); ap.add_argument('--bs', type=int, default=48); a = ap.parse_args()
    rows = {(r['image'], r['caption_idx']): r for r in map(json.loads, open(f'{ROOT}/parsed_captions.jsonl'))}
    parsed = {k: r['parsed'] for k, r in rows.items() if r['parsed']}
    person = collections.defaultdict(list)
    for x in select(0): person[x['id']].append(x['file_path'])
    want = {x['file_path'] for x in select(a.sample)}; keys = [k for k in parsed if k[0] in want]
    if a.cross:
        out, have = f'{ROOT}/grounding_cross_shard{a.shard}of{a.nshards}.jsonl', glob.glob(f'{ROOT}/grounding_cross_shard*of*.jsonl')
        pairs = [(n, c, t) for n, c in keys for t in person[rows[n, c]['id']] if t != n]
    else:
        out = f'{ROOT}/grounding_annotations.jsonl'; have = glob.glob(out); pairs = [(n, c, n) for n, c in keys]
    pairs = sorted(pairs)[a.shard::a.nshards]
    done = {(r.get('caption_image', r['image']), r['caption_idx'], r['image']) for f in have for r in map(json.loads, open(f))}
    todo = [p for p in pairs if p not in done]
    print(f'{"cross" if a.cross else "own"}: {len(pairs)} pairs, {len(pairs) - len(todo)} done, {len(todo)} to do', flush=True)
    if not todo: sys.exit()
    owl = Owl('cuda' if torch.cuda.is_available() else 'cpu', a.bs); t0 = time.time(); n = 0
    with open(out, 'a') as f:
        for batch in DataLoader(Pairs(todo), batch_size=32, num_workers=a.workers, collate_fn=lambda b: b):
            for (im, ci, t), G in ground(owl, batch, parsed):
                r = rows[im, ci]
                line = {'caption_image': im, 'caption_idx': ci, 'image': t, 'id': r['id']} if a.cross else {'image': im, 'id': r['id'], 'caption_idx': ci, 'caption': r['caption']}
                f.write(json.dumps({**line, 'groundings': G}, ensure_ascii=False) + '\n')
            f.flush(); n += len(batch)
            if n % 640 < 32 or n == len(todo): print(f'{n}/{len(todo)}  {time.time()-t0:.0f}s', flush=True)
````

## A8. `/mnt/data/ishant/datasets/T2I-VeRW/parse_all.py`

````python
"""Step 1: Qwen3-4B turns each caption into {part: [[text, object, count], ...]}.  Writes JSON lines; finished images are skipped on restart."""
import argparse, json, random, re, time, os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = '/mnt/data/ishant/datasets/T2I-VeRW'
ANNO = f'{ROOT}/annotations/reid_with_mask_prompt_and_boxes_filepath_prefixid_idsplit_70_30.json'
KEYS = ['body','hood','roof','windshield','rear_window','side_windows','grille','headlights','tail_lights','other_lights',
        'front_bumper','rear_bumper','trunk','doors','mirrors','wheels','dashboard','interior','other']
SYS = f"""You split a vehicle description into JSON: part -> list of details. Each detail is [text, object, count].

Allowed parts (use only these, and only the ones the text mentions): {', '.join(KEYS)}

text: the detail copied from the description. Do not add, guess or drop anything. State every detail once. If a part has a separate object on it, give the object its own detail ("black rear bumper with dual exhaust outlets" is two details).
object: what to look for in the image, as a short singular phrase with its colour and shape, without numbers or location words. If the detail only describes the part itself, name the part ("five-spoke silver wheel", "rectangular headlight").
count: how many of that object the text mentions. "three stickers" is 3; "dual", "a pair of" and "on both sides" are 2; a plural without a number ("headlights", "roof rails") is 2; otherwise 1. Numbers inside a description ("five-spoke", "three-bar grille") are not counts.

Where details go:
- "body" always holds the vehicle's main colour and type, and nothing else.
- A sticker or object goes under the part it is located on. Anything on the dashboard goes under "dashboard", even if it is seen through the windshield.
- "roof" includes sunroof, roof rails, roof rack, spoiler and antenna. "doors" includes side panels, side trim and door handles.
- "other_lights" includes fog lights, high-mount brake lights, turn signals and reflectors.
- "interior" is for things inside the car that are not on the dashboard (seats, driver, hanging ornaments, toys).
- Use "other" only if no part fits.
Output only the JSON."""
EX_IN = ("Red hatchback with a black roof spoiler, round headlights with clear lenses, and six-spoke silver wheels. Three yellow stickers are in the lower left corner "
         "of the front windshield, a blue cup is visible on the dashboard through the windshield, and the black rear bumper has dual exhaust outlets.")
EX_OUT = json.dumps({"body": [["red hatchback", "red hatchback", 1]], "roof": [["black roof spoiler", "black roof spoiler", 1]],
    "headlights": [["round headlights with clear lenses", "round headlight", 2]], "wheels": [["six-spoke silver wheels", "six-spoke silver wheel", 2]],
    "windshield": [["three yellow stickers in the lower left corner", "yellow sticker", 3]], "dashboard": [["blue cup", "blue cup", 1]],
    "rear_bumper": [["black rear bumper", "black rear bumper", 1], ["dual exhaust outlets", "exhaust outlet", 2]]})

FIX = [(r'tail ?light', 'tail_lights'), (r'headlight', 'headlights'), (r'(?<!steering )wheel\b', 'wheels'), (r'(?<!rearview )(?<!rear-view )mirror\b', 'mirrors')]

def check(s):
    """Parsed dict, or None if the output is not what we asked for."""
    try: p = json.loads(re.sub(r'^```(json)?|```$', '', s.strip()).strip())
    except Exception: return None
    out = {}
    if not isinstance(p, dict): return None
    for k, v in p.items():
        if not isinstance(v, list): return None
        for d in v:
            if not (isinstance(d, list) and len(d) == 3 and isinstance(d[0], str) and isinstance(d[1], str)): return None
            try: c = max(1, min(10, int(d[2])))
            except Exception: return None
            key = next((f for r, f in FIX if re.search(r, d[1].lower())), k if k in KEYS else 'other')     # these objects always belong to their own part
            out.setdefault(key, []).append([d[0], d[1], c])
    return out or None

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=f'{ROOT}/parsed_captions.jsonl')
    ap.add_argument('--batch', type=int, default=128); ap.add_argument('--images', help='comma-separated image names, for tests'); a = ap.parse_args()
    data = json.load(open(ANNO))
    if a.images: want = set(a.images.split(',')); data = [x for x in data if x['file_path'] in want]
    done = {json.loads(l)['image'] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = sorted((x for x in data if x['file_path'] not in done), key=lambda x: len(x['captions'][0]))     # similar lengths together
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    M = 'Qwen/Qwen3-4B-Instruct-2507'
    tok = AutoTokenizer.from_pretrained(M, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).eval().to(dev)
    def gen(caps, **kw):
        t = [tok.apply_chat_template([{'role':'system','content':SYS},{'role':'user','content':EX_IN},{'role':'assistant','content':EX_OUT},{'role':'user','content':c}],
                                     add_generation_prompt=True, tokenize=False) for c in caps]
        x = tok(t, return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
        with torch.inference_mode(): y = model.generate(**x, max_new_tokens=900, **kw)
        return tok.batch_decode(y[:, x['input_ids'].shape[1]:], skip_special_tokens=True)
    greedy = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    t0, bad = time.time(), 0; print(f'{len(done)} done, {len(todo)} to do on {dev}', flush=True)
    with open(a.out, 'a') as f:
        for i in range(0, len(todo), a.batch):
            b = todo[i:i+a.batch]; caps = [x['captions'][0] for x in b]; res = [check(s) for s in gen(caps, **greedy)]
            for j, r in enumerate(res):
                for _ in range(3):                                     # rare bad JSON: try again with a little randomness
                    if res[j]: break
                    res[j] = check(gen([caps[j]], do_sample=True, temperature=.5)[0])
                bad += res[j] is None
                f.write(json.dumps({'image': b[j]['file_path'], 'caption': caps[j], 'parsed': res[j]}, ensure_ascii=False) + '\n')
            f.flush(); print(f'{i+len(b)}/{len(todo)}  {time.time()-t0:.0f}s  unparsed {bad}', flush=True)
````

## A9. `/mnt/data/ishant/datasets/T2I-VeRW/ground_all.py`

````python
"""Steps 2-3: OWLv2 finds each part, crops to it, and keeps the `count` best boxes for each object.  Writes JSON lines; finished images are skipped on restart."""
import argparse, json, os, time, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_image, ImageReadMode
from transformers import AutoTokenizer, AutoModelForZeroShotObjectDetection

ROOT = '/mnt/data/ishant/datasets/T2I-VeRW'
ANNO = f'{ROOT}/annotations/reid_with_mask_prompt_and_boxes_filepath_prefixid_idsplit_70_30.json'
M = 'google/owlv2-base-patch16-ensemble'
PART = {'hood':'car hood','roof':'car roof','windshield':'windshield','rear_window':'rear window','side_windows':'side window','grille':'front grille',
        'headlights':'headlight','tail_lights':'tail light','front_bumper':'front bumper','rear_bumper':'rear bumper','trunk':'trunk',
        'doors':'car door','mirrors':'side mirror','wheels':'wheel','dashboard':'windshield','interior':'windshield'}     # body, other, other_lights: whole image
MULTI = {'headlights','tail_lights','mirrors','wheels'}        # the parts themselves come in pairs: one box in each instance
MEAN, STD = torch.tensor([.48145466,.4578275,.40821073]).view(3,1,1), torch.tensor([.26862954,.26130258,.27577711]).view(3,1,1)

class Images(Dataset):
    def __init__(s, names): s.n = names
    def __len__(s): return len(s.n)
    def __getitem__(s, i): return s.n[i], read_image(f'{ROOT}/{s.n[i]}', ImageReadMode.RGB)

def prep(im):                                                  # same steps as the OWLv2 processor: pad to a square with grey, resize to 960, normalise
    c, h, w = im.shape; m = max(h, w)
    x = F.pad(im.float() / 255, (0, m-w, 0, m-h), value=.5)
    x = F.interpolate(x[None], (960, 960), mode='bilinear', antialias=True, align_corners=False)[0]
    return (x - MEAN.to(x.device)) / STD.to(x.device)

def iou(a, b, ios=False):
    x = (torch.min(a[2], b[:,2]) - torch.max(a[0], b[:,0])).clamp(0); y = (torch.min(a[3], b[:,3]) - torch.max(a[1], b[:,1])).clamp(0)
    A = (a[2]-a[0])*(a[3]-a[1]); B = (b[:,2]-b[:,0])*(b[:,3]-b[:,1]); i = x*y
    return i / (torch.min(A, B) if ios else A+B-i).clamp(min=1e-6)

def pick(boxes, scores, k, floor=0.0, ios=False):              # k best boxes that don't overlap; the first one is always kept
    out, s = [], scores.clone()
    while len(out) < k:
        i = int(s.argmax())
        if s[i] <= (floor if out else -1): break
        out.append((boxes[i].tolist(), float(s[i]))); s[iou(boxes[i], boxes, ios) > .5] = -1
    return out

class Owl:
    def __init__(s, dev, bs=48):
        s.bs = bs
        s.dev = dev; s.tok = AutoTokenizer.from_pretrained(M); s.model = AutoModelForZeroShotObjectDetection.from_pretrained(M).eval().to(dev); s.cache = {}
    def ids(s, q):
        if q not in s.cache: s.cache[q] = s.tok(q.lower(), padding='max_length', truncation=True, max_length=16, return_tensors='pt')
        return s.cache[q]
    def __call__(s, crops, queries):                    # crops: CHW uint8 tensors; queries: list of lists.  -> per crop, per query: (boxes xyxy in crop pixels, scores)
        res = []
        bs = s.bs
        for i in range(0, len(crops), bs):
            c, q = crops[i:i+bs], queries[i:i+bs]; n = max(map(len, q)); flat = [t for x in q for t in x + [' ']*(n-len(x))]
            ids = torch.cat([s.ids(t)['input_ids'] for t in flat]).to(s.dev); att = torch.cat([s.ids(t)['attention_mask'] for t in flat]).to(s.dev)
            px = torch.stack([prep(x.to(s.dev)) for x in c])
            with torch.inference_mode(), torch.autocast(s.dev, dtype=torch.float16, enabled=s.dev == 'cuda'): o = s.model(input_ids=ids, attention_mask=att, pixel_values=px)
            lo = o.logits.float().sigmoid(); bx = o.pred_boxes.float()
            for j, x in enumerate(c):
                h, w = x.shape[1:]; m = max(h, w); b = bx[j]*m; b = torch.stack([b[:,0]-b[:,2]/2, b[:,1]-b[:,3]/2, b[:,0]+b[:,2]/2, b[:,1]+b[:,3]/2], 1)
                b[:,[0,2]] = b[:,[0,2]].clamp(0, w); b[:,[1,3]] = b[:,[1,3]].clamp(0, h); b = b.cpu(); sc = lo[j].cpu()
                res.append([(b, sc[:,k]) for k in range(len(q[j]))])
        return res

def rnd(bs, dx=0, dy=0): return [[[round(b[0]+dx,1), round(b[1]+dy,1), round(b[2]+dx,1), round(b[3]+dy,1)], round(s,4)] for b, s in bs]

def ground(owl, batch, parsed):
    # 1) full image: part boxes, plus details that are searched for in the whole image
    need, Q = [], []
    for name, im in batch:
        p = parsed[name]; q = []
        for k, ds in p.items():
            if k in PART: q.append(PART[k])
            else: q += [d[1] for d in ds]
        Q.append(list(dict.fromkeys(q)) or ['car'])
    full = owl([im for _, im in batch], Q); out, crops, cq, back = [], [], [], []
    for (name, im), q, r in zip(batch, Q, full):
        r = dict(zip(q, r)); G = []; H, W = im.shape[1:]
        for k, ds in parsed[name].items():
            if k not in PART:
                for t, o, c in ds: G.append(dict(part=k, text=t, object=o, count=c, part_boxes=[], boxes=rnd(pick(*r[o], c))))
                continue
            n = max([2]+[d[2] for d in ds]) if k in MULTI else 1
            parts = pick(*r[PART[k]], min(n, 4), floor=.10)
            for t, o, c in ds: G.append(dict(part=k, text=t, object=o, count=c, part_boxes=rnd(parts), boxes=[]))
            for (a, b, x, y), _ in parts:
                e = .08*max(x-a, y-b); a, b, x, y = int(max(0,a-e)), int(max(0,b-e)), int(min(W,x+e)), int(min(H,y+e))
                crops.append(im[:, b:max(y,b+1), a:max(x,a+1)]); cq.append([d[1] for d in ds]); back.append((G[-len(ds):], a, b, k in MULTI))
        out.append((name, G))
    # 2) part crops: the `count` best boxes for each detail
    for (gs, a, b, multi), r in zip(back, owl(crops, cq)):
        for g, (bx, sc) in zip(gs, r): g['boxes'] += rnd(pick(bx, sc, 1 if multi else g['count'], ios=True), a, b)
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--parsed', default=f'{ROOT}/parsed_captions.jsonl'); ap.add_argument('--out', default=f'{ROOT}/grounding_annotations.jsonl')
    ap.add_argument('--workers', type=int, default=12); ap.add_argument('--bs', type=int, default=48); a = ap.parse_args()
    rows = {r['image']: r for r in map(json.loads, open(a.parsed))}; meta = {x['file_path']: x for x in json.load(open(ANNO))}
    done = {json.loads(l)['image'] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [n for n, r in rows.items() if n not in done and r['parsed']]; parsed = {n: r['parsed'] for n, r in rows.items() if r['parsed']}
    print(f'{len(done)} done, {len(todo)} to do, {sum(not r["parsed"] for r in rows.values())} captions could not be parsed', flush=True)
    owl = Owl('cuda' if torch.cuda.is_available() else 'cpu', a.bs); t0 = time.time()
    dl = DataLoader(Images(todo), batch_size=32, num_workers=a.workers, collate_fn=lambda b: b); n = 0
    with open(a.out, 'a') as f:
        for batch in dl:
            for name, G in ground(owl, batch, parsed):
                m = meta[name]; f.write(json.dumps({'image': name, 'id': m['id'], 'split': m['split'], 'caption': rows[name]['caption'], 'groundings': G}, ensure_ascii=False) + '\n')
            f.flush(); n += len(batch)
            if n % 320 < 32: print(f'{n}/{len(todo)}  {time.time()-t0:.0f}s', flush=True)
````

## A10. `/mnt/data/ishant/datasets/T2I-VeRW/ground_cross.py`

````python
"""Cross-image grounding: each train caption's parsed details grounded on every OTHER train image of the same vehicle id,
with exactly the same OWLv2 steps as ground_all.py (part crop -> `count` best value boxes, no threshold; scores kept so
that 'absent' can be decided later by a cutoff).  Writes one JSON line per (caption image, target image) pair:
    {caption_image, image, id, groundings: [...same fields as grounding_annotations.jsonl...]}
--shard i --nshards n splits the pairs for several GPUs.  Finished pairs are skipped on restart."""
import argparse, json, os, time, collections, torch
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_image, ImageReadMode
from ground_all import ROOT, ANNO, Owl, ground

class Pairs(Dataset):
    def __init__(s, pairs): s.p = pairs
    def __len__(s): return len(s.p)
    def __getitem__(s, i): cap, img = s.p[i]; return f'{cap}|{img}', read_image(f'{ROOT}/{img}', ImageReadMode.RGB)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--parsed', default=f'{ROOT}/parsed_captions.jsonl')
    ap.add_argument('--out', default=None); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--workers', type=int, default=12); ap.add_argument('--bs', type=int, default=48); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    out = a.out or f'{ROOT}/grounding_cross_shard{a.shard}of{a.nshards}.jsonl'
    rows = {r['image']: r for r in map(json.loads, open(a.parsed))}
    imgs, pid = collections.defaultdict(list), {}
    for x in json.load(open(ANNO)):
        if x['split'] == 'train': imgs[x['id']].append(x['file_path']); pid[x['file_path']] = x['id']
    pairs = sorted((c, t) for ims in imgs.values() for c in ims if rows.get(c, {}).get('parsed') for t in ims if t != c)
    pairs = pairs[a.shard::a.nshards]
    done = {(r['caption_image'], r['image']) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    todo = [p for p in pairs if p not in done]
    if a.limit: todo = todo[:a.limit]
    parsed = {f'{c}|{t}': rows[c]['parsed'] for c, t in todo}
    print(f'shard {a.shard}/{a.nshards}: {len(pairs)} pairs, {len(done)} done, {len(todo)} to do', flush=True)
    owl = Owl('cuda' if torch.cuda.is_available() else 'cpu', a.bs); t0 = time.time(); n = 0
    dl = DataLoader(Pairs(todo), batch_size=32, num_workers=a.workers, collate_fn=lambda b: b)
    with open(out, 'a') as f:
        for batch in dl:
            for key, G in ground(owl, batch, parsed):
                c, t = key.split('|')
                f.write(json.dumps({'caption_image': c, 'image': t, 'id': pid[t], 'groundings': G}, ensure_ascii=False) + '\n')
            f.flush(); n += len(batch)
            if n % 640 < 32: print(f'{n}/{len(todo)}  {time.time()-t0:.0f}s', flush=True)
    print(f'shard done: {n} pairs in {time.time()-t0:.0f}s', flush=True)
````
