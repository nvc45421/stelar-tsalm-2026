#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=eegpt_bcic2a
#SBATCH --output=logs/bcic2a/eegpt_bcic2a_%j.out
#SBATCH --error=logs/bcic2a/eegpt_bcic2a_%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1            # Request 1 GPU
#SBATCH --time=24:00:00           # Max run time (HH:MM:SS)

set -eo pipefail

# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT
# seed 7 42 123

srun python downstream/run_downstream.py \
  --task BCIC2a \
  --scheme eegpt \
  --dataset_channel_set BCIC2a \
  --model_channel_set BCICIV2a_22_CHANNELS_EEGPT \
  --tag large \
  --pretrain_ckpt checkpoints/EEGPT/eegpt_mcae_58chs_4s_large4E.ckpt \
  --split loso \
  --val_ratio 0 \
  --bcic2a_path ${DATA_PATH}/BCIC2a_processed/eegpt \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 100 \
  --grad_clip 1.0 \
  --head_type eegpt_probe \
  --seq_len 1024 --patch 64 \
  --seed 123 \
  --log_root ${LOG_ROOT}
