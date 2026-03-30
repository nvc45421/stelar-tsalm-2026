#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=labram_bcic2a
#SBATCH --output=logs/labram_bcic2a_%j.out
#SBATCH --error=logs/labram_bcic2a_%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1           # Request 1 GPU
#SBATCH --time=24:00:00           # Max run time (HH:MM:SS)
# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT

# LaBraM BCIC2a LOSO run
srun python downstream/run_downstream.py \
  --task BCIC2a \
  --scheme labram \
  --pretrain_ckpt checkpoints/LaBraM/labram-base.pth \
  --split loso \
  --val_ratio 0 \
  --bcic2a_path ${DATA_PATH}/BCIC2a_processed/cbramod \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 100 \
  --head_type flatten \
  --log_root ${LOG_ROOT} \
  --grad_clip 1.0 \
  --seq_len 800 --patch 200 \
  --labram_model labram_base_patch200_200 \
  --labram_handle_remainder crop \
  --seed 7 \
  --freeze_encoder

# # LaBraM BCIC2a LOSO run
