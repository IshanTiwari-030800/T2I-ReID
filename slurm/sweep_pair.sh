#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --partition=debug

# =============================================================================
# Hyperparameter sweep of train_slots.py: several single-GPU runs side by side on ONE GPU. Usage:
#
#   sbatch --job-name=t2i-sweep --output=logs/slurm/%x_%j.log slurm/sweep_pair.sh "name1 key=value ..." "name2 key=value ..."
#
# Every run: held-out 20% of train ids as validation, no weights or resume files (disk quota), wandb project
# t2i-reid with tag sweep, outputs in logs/sweep/<name>.
# =============================================================================

set -uo pipefail
PROJECT_DIR="/mnt/data/ishant/T2I-ReID"
PY=/mnt/data/ishant/venvs/t2i-reid/bin/python
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True

GPU_UUIDS=(GPU-eb46644a8c5d4e1f GPU-d15214a684825ef4 GPU-671a6b2f23cd8ce6 GPU-6796b15664f9f25f
           GPU-17b7be1aa9004ca8 GPU-a5ff767c22fb3096 GPU-428ca7e1eef4565b GPU-9a4d4be11adce22a)
SLOT=${SLURM_JOB_GPUS%%[,-]*}
export ROCR_VISIBLE_DEVICES="${GPU_UUIDS[$SLOT]}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4

cd "$PROJECT_DIR"
echo "Job ${SLURM_JOB_ID:-none} on GPU slot $SLOT ($ROCR_VISIBLE_DEVICES), $(date), commit $(git rev-parse --short HEAD) (dirty)"
COMMON="data.holdout_frac=0.2 save.weights=false save.resume=false resume=false data.num_workers=10 wandb.tags=[slot_retrieval,sweep]"
pids=()
for spec in "$@"; do
    name=${spec%% *}; over=${spec#"$name"}
    [ "$over" = "$spec" ] && over=""
    mkdir -p logs/sweep/$name
    echo "launch $name:$over"
    $PY train_slots.py --config configs/slot_retrieval.yaml $COMMON output_dir=$PROJECT_DIR/logs/sweep/$name wandb.name=sweep_$name $over \
        > logs/sweep/$name/stdout.txt 2>&1 &
    pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait $p || status=1; done
echo "Done at $(date), status $status"
exit $status
