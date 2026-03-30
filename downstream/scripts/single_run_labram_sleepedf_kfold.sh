#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=labram_sleep
#SBATCH --output=logs/sleep/labram_sleep%j.out
#SBATCH --error=logs/sleep/labram_sleep%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1            # Request 1 GPU
#SBATCH --time=24:00:00           # Max run time (HH:MM:SS)

# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT


# ---------- run (LaBraM, TUEV K-fold) ----------
srun python downstream/run_sleep.py \
  --task SLEEPEDF \
  --scheme labram \
  --dataset_channel_set SLEEPEDF \
  --pretrain_ckpt checkpoints/LaBraM/labram-base.pth \
  --split 5fold \
  --tag large \
  --sleepedf_path ${DATA_PATH}/sleep_edf_stelar_no_zscore \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type flatten \
  --seq_len 6000 \
  --patch 200 \
  --log_root ${LOG_ROOT} \
  --grad_clip 1.0 \
  --seed 123
  # --freeze_encoder
