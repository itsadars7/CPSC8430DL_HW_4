#!/bin/bash
#SBATCH --job-name=hw4_GANs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint='gpu_v100_16gb|gpu_v100_32gb'
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=48:00:00
#SBATCH -o logs/%x_%A.out
#SBATCH -e logs/%x_%A.err

set -euo pipefail
mkdir -p logs

PY="$(command -v python3 || command -v python)"

echo "Running on GPU: $CUDA_VISIBLE_DEVICES"

#  Models 
# If no arguments given, run all 3: dcgan, wgangp, acgan
# if [ "$#" -gt 0 ]; then
if [ "$#" -gt 0 ]; then
    MODELS=("$@")
else
    MODELS=("dcgan" "wgangp" "acgan")
fi

echo "Models to train: ${MODELS[*]}"

# Training loop (sequential on one GPU) 
for MODEL in "${MODELS[@]}"; do
    echo "==========================================="
    echo "Starting training for model: $MODEL"
    echo "==========================================="

    EXTRA_ARGS=""
    if [ "$MODEL" = "wgangp" ]; then
        EXTRA_ARGS="--lr 1e-4"
    fi

    srun "$PY" train_gans.py \
        --model "$MODEL" \
        --epochs 100 \
        --batch 128 \
        --device cuda \
        $EXTRA_ARGS

    echo "Finished training for model: $MODEL"
done

echo "All requested models finished."