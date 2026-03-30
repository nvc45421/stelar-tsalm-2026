#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=faced_stelar
#SBATCH --output=logs/faced/faced_stelar_tiny_%j.out
#SBATCH --error=logs/faced/faced_stelar_tiny_%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
set -eo pipefail

# ------------------ Env ------------------
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT

# ------------------ Run FACED (4-fold) ------------------
srun python downstream/run_faced.py \
  --faced_path "${DATA_PATH}/faced_stelar_no_zscore" \
  --scheme stelar_patch_adapt \
  --dataset_channel_set FACED \
  --model_channel_set FACED \
  --tag tiny \
  --devices 0 \
  --batch_size 64 \
  --epochs 100 \
  --num_classes 9 \
  --head_type eegpt_probe \
  --seq_len 2000 \
  --patch 100 \
  --transformer crisscross \
  --rope_time --no-rope_chan --rope_dim_frac 1.0 --rope_interp_time 1.0 --rope_interp_chan 1.0 \
  --no-use_dynamic_pe \
  --use_chan_conv \
  --no-use_time_chan_conv --chan_max_norm 1.0 \
  --scale_div 100.0 \
  --version 0 --epoch_select best \
  --grad_clip 1.0 \
  --seed 42 \
  --max_lr_head 0.0025 \
  --max_lr_enc 0.0001 \
  --log_root ${LOG_ROOT} \
  --pretrain_max_lr 1e-04 \
  --pretrain_dir ${PRETRAIN_DIR}
  # --freeze_encoder 
