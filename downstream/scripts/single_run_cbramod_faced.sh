#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=cbramod_faced
#SBATCH --output=logs/faced_cbramod_faced%j.out
#SBATCH --error=logs/faced_cbramod_faced%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1            # Request 1 GPU
#SBATCH --time=24:00:00           # Max run time (HH:MM:SS)

# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

# (optional) faster dataloading on many-core nodes
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd $PROJECT_ROOT


srun python downstream/run_faced.py \
  --in_chans 32 \
  --scheme cbramod \
  --pretrain_ckpt "checkpoints/CBraMod/pretrained_weights.pth" \
  --faced_path "${DATA_PATH}/faced_stelar_no_zscore" \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 100 \
  --head_type all_patch_reps \
  --dropout 0.5 \
  --seq_len 2000 \
  --patch 200 \
  --scheduler onecycle \
  --max_lr_head 5e-4 \
  --max_lr_enc 1e-4 \
  --wd_head 1e-2 \
  --wd_enc 1e-2 \
  --seed 123 \
  --log_root ${LOG_ROOT}
  --freeze_encoder


