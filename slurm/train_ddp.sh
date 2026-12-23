#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --partition=debug

# =============================================================================
# One DDP T2I-ReID run (train_slots.py) on as many GPUs as the job holds (default 2; sbatch --gres=gpu:1 for one). Usage:
#
#   sbatch --job-name=t2i-slots --output=logs/slurm/%x_%j.log slurm/train_ddp.sh configs/slot_retrieval.yaml [key=value ...]
#
# Resumes from <output_dir>/checkpoint_latest.pth when it exists, so the same command can be resubmitted.
# =============================================================================

set -euo pipefail

CONFIG="$1"; shift
PROJECT_DIR="/mnt/data/ishant/T2I-ReID"
PY=/mnt/data/ishant/venvs/t2i-reid/bin/python

export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True

# --- GPU pinning: physical GPU index == Slurm slot (same scheme as slurm/train.sh) ---
GPU_UUIDS=(GPU-eb46644a8c5d4e1f GPU-d15214a684825ef4 GPU-671a6b2f23cd8ce6 GPU-6796b15664f9f25f
           GPU-17b7be1aa9004ca8 GPU-a5ff767c22fb3096 GPU-428ca7e1eef4565b GPU-9a4d4be11adce22a)
JOB_GPUS="${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:?no Slurm GPU slots}}"
slots=()
for part in ${JOB_GPUS//,/ }; do
    for i in $(seq ${part%-*} ${part#*-}); do slots+=("$i"); done
done
NGPU=${#slots[@]}
uuids=(); for s in "${slots[@]}"; do uuids+=("${GPU_UUIDS[$s]}"); done
export ROCR_VISIBLE_DEVICES="$(IFS=,; echo "${uuids[*]}")"
export HIP_VISIBLE_DEVICES="$(seq -s, 0 $((NGPU - 1)))"
export CUDA_VISIBLE_DEVICES="$HIP_VISIBLE_DEVICES"
export OMP_NUM_THREADS=8

cd "$PROJECT_DIR"
echo "============================================"
echo "Job ID:  ${SLURM_JOB_ID:-none}"
echo "Config:  $CONFIG $*"
echo "Node:    $(hostname)"
echo "Date:    $(date)"
echo "Commit:  $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . || echo ' (dirty)')"
echo "GPUs:    physical ${slots[*]} ($ROCR_VISIBLE_DEVICES)"
$PY -c "import torch; assert torch.cuda.device_count() == $NGPU, torch.cuda.device_count(); print('GPU:', torch.cuda.get_device_name(0))"
echo "============================================"

$PY -m torch.distributed.run --standalone --nproc_per_node $NGPU train_slots.py --config "$CONFIG" "$@"

echo "Done at $(date)"
