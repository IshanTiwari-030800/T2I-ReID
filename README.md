# T2I-ReID

Text-to-image re-identification on T2I-VeRW (vehicles) and CUHK-PEDES (people), built on CLIP ViT-B/16.

## Setup

```bash
python3.10 -m venv /mnt/data/ishant/venvs/t2i-reid
source /mnt/data/ishant/venvs/t2i-reid/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

Python 3.10, PyTorch 2.6.0, ROCm 6.2.4 (AMD GPUs). `pip install -e .` makes the repo importable as `t2i_reid`. The launchers use this venv path and the repo path `/mnt/data/ishant/T2I-ReID`; change `PY` and `PROJECT_DIR` in `slurm/*.sh` if yours differ.

**Datasets.** Set `data.root` to the dataset folder:

| Dataset | Needed in the folder |
|---|---|
| T2I-VeRW | `images/`, `annotations/reid_with_mask_prompt_and_boxes_filepath_prefixid_idsplit_70_30.json` |
| CUHK-PEDES | `imgs/`, `caption_all_split.json` |

`train_slots.py` also needs `grounding_annotations.jsonl` and `grounding_cross_shard*of*.jsonl` in the same folder. How they are made is described in `GROUNDING_AND_TRAINING_README.md`.

**CLIP weights.** ViT-B/16 is downloaded to `~/.cache/clip/` on first use.

## Training

Run from the repo root. Settings after the config override it, as `key=value` pairs.

### Single-GPU experiments (`train.py`)

```bash
mkdir -p logs/slurm
sbatch --job-name=t2i-exp1 --output=logs/slurm/%x_%j.log \
  slurm/train.sh configs/exp1_baseline.yaml output_dir=$PWD/logs/<run>
```

| Config | Model (`model.arch`) |
|---|---|
| `configs/exp1_baseline.yaml` | Text-guided deformable sampling (`text_guided_deformable`) |
| `configs/exp2_patch_query.yaml` | Text-conditioned patch queries (`patch_query_deformable`) |
| `configs/exp2_control_no_text.yaml` | Same, without the text (`model.text_conditioning=false`) |
| `configs/exp4_pseudo_text.yaml` | Pseudo-text tokens (`pseudo_text`) |
| `configs/exp1_baseline.yaml model.arch=dual_encoder` | Plain CLIP, no extra modules |

All of these train on T2I-VeRW.

### Slot retrieval (`train_slots.py`)

Uses every GPU the job holds (2 by default):

```bash
sbatch --job-name=t2i-slots --output=logs/slurm/%x_%j.log \
  slurm/train_ddp.sh configs/slot_retrieval.yaml output_dir=$PWD/logs/<run>
```

For one GPU, add `--gres=gpu:1 --cpus-per-task=16` to `sbatch`.

| Config | Run |
|---|---|
| `configs/slot_retrieval.yaml` | T2I-VeRW |
| `configs/slot_retrieval_cuhk.yaml` | CUHK-PEDES, 20 people x 4 images per batch |
| `configs/slot_retrieval_cuhk_random.yaml` | CUHK-PEDES, random batches |
| `configs/sdm_id_cuhk.yaml` | CUHK-PEDES, SDM + ID losses only, no grounding |

### Options

- **Run folder:** always pass a new `output_dir`. The defaults in the configs are the folders of finished runs.
- **Resuming:** submit the same command again; it continues from `checkpoint_latest.pth`.
- **Quick test of `train.py`:** `sbatch --output=logs/slurm/%x_%j.log slurm/smoke.sh <config>` runs three short epochs, including a resume.
- **Several small slot runs on one GPU:** `slurm/sweep_pair.sh` (usage in its header).

`output_dir` holds `model_best.pth`, `model_final.pth` and `train_log.txt`. Evaluation runs during training, every `log.eval_every` epochs.
