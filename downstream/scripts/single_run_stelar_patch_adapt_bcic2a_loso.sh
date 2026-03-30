#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=bcic2a_stelar
#SBATCH --output=logs/bcic2a/base_stelar_bcic2a_%j.out
#SBATCH --error=logs/bcic2a/base_stelar_bcic2a_%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1            # Request 1 GPU
#SBATCH --time=24:00:00           # Max run time (HH:MM:SS)
# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT


srun python downstream/run_bcic2a.py \
  --scheme stelar_patch_adapt \
  --tag base --variant D --preprocess rep --encoder full_token \
  --split loso --val_ratio 0 \
  --bcic2a_path ${DATA_PATH}/BCIC2a_processed/stelar \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 --epochs 100 \
  --head_type eegpt_probe \
  --dropout 0.5 \
  --seq_len 800 --patch 50 \
  --transformer crisscross \
  --rope_time --no-rope_chan --rope_dim_frac 1.0 --rope_interp_time 1.0 --rope_interp_chan 1.0 \
  --no-use_dynamic_pe \
  --use_chan_conv --no-use_time_chan_conv --chan_max_norm 1.0 \
  --version 0 --epoch_select best \
  --grad_clip "1.0" \
  --seed 42 \
  --log_root ${LOG_ROOT} \
  --pretrain_max_lr 1e-04 \
  --pretrain_dir ${PRETRAIN_DIR}
  # --freeze_encoder 

