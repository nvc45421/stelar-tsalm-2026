#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=eegpt_faced
#SBATCH --output=logs/faced/eegpt_faced_%j.out
#SBATCH --error=logs/faced/eegpt_faced_%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1            # Request 1 GPU
#SBATCH --time=24:00:00           # Max run time (HH:MM:SS)

# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT
# seed 7 42 123
srun python downstream/run_faced.py \
  --dataset_channel_set FACED \
  --model_channel_set FACED_EEGPT \
  --num_classes 9 \
  --scheme eegpt \
  --tag large \
  --pretrain_ckpt checkpoints/EEGPT/eegpt_mcae_58chs_4s_large4E.ckpt \
  --faced_path "${DATA_PATH}/faced_eegpt" \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 100 \
  --grad_clip 1.0 \
  --head_type eegpt_probe \
  --no-use_dynamic_pe \
  --use_chan_conv \
  --seq_len 2560 --patch 64 \
  --seed 123 \
  --log_root ${LOG_ROOT}
  # --freeze_encoder
