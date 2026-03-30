#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=labram_faced
#SBATCH --output=logs/faced/labram_faced%j.out
#SBATCH --error=logs/faced/labram_faced%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1            # Request 1 GPU
#SBATCH --time=24:00:00           # Max run time (HH:MM:SS)

# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT

srun python downstream/run_faced.py \
  --dataset_channel_set FACED \
  --model_channel_set FACED \
  --num_classes 9 \
  --scheme labram \
  --pretrain_ckpt checkpoints/LaBraM/labram-base.pth \
  --faced_path "${DATA_PATH}/faced_stelar_no_zscore" \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 100 \
  --grad_clip 1.0 \
  --head_type flatten \
  --no-use_dynamic_pe \
  --use_chan_conv \
  --seq_len 2000 --patch 200 \
  --log_root ${LOG_ROOT} \
  --seed 123 
  # --freeze_encoder