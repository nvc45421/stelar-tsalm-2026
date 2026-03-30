#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=labram_physiomi
#SBATCH --output=logs/physiomi/labram_physiomi_%j.out
#SBATCH --error=logs/physiomi/labram_physiomi_%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1              # 1 GPU
#SBATCH --time=24:00:00           # HH:MM:SS
# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT

# NOTE:
#   • PhysioMI split controls come from finetune_configs.py:
#       PHYSIOMI_PATH (overridable here via --physiomi_path)
#       PHYSIOMI_TEST_FOLD_INDEX (e.g., 4)   --> fixed outer test fold
#       PHYSIOMI_CV_FOLD_INDEX (None or 0..3)--> which inner val fold; None = run all 4
#   • Make sure finetune_configs sets these appropriately.

srun python downstream/run_downstream.py \
  --task PhysioMI \
  --in_chans 64 \
  --scheme labram \
  --pretrain_ckpt checkpoints/LaBraM/labram-base.pth \
  --physiomi_path "${DATA_PATH}/PhysioMI/processed_cbramod" \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type flatten \
  --seq_len 800 \
  --patch 200 \
  --grad_clip 1.0 \
  --log_root ${LOG_ROOT} \
  --seed 42
  # --freeze_encoder
