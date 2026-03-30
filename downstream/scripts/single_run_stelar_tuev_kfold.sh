#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=tuev_stelar
#SBATCH --output=logs/tuev/tuev_stelar_little%j.out
#SBATCH --error=logs/tuev/tuev_stelar_little%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
set -eo pipefail

# ------------------ Env ------------------
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT
# seed 7 42 123

# # # # no visible, kv only 0.5 0.5, decoupled Lr
srun python downstream/run_tuev.py \
  --tuev_path "${DATA_PATH}/TUEV/processed_stelar" \
  --scheme stelar_patch_adapt_tuev \
  --dataset_channel_set TUEV_EEGPT \
  --model_channel_set TUEV \
  --tag little \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --num_classes 6 \
  --head_type eegpt_probe \
  --seq_len 1000 \
  --patch 200 \
  --transformer crisscross \
  --rope_time --no-rope_chan --rope_dim_frac 1.0 --rope_interp_time 1.0 --rope_interp_chan 1.0 \
  --no-use_dynamic_pe \
  --no-use_chan_conv \
  --use_time_chan_conv --chan_max_norm 1.0 --conv_kernel_time 55 --conv_dropout 0.8 \
  --version 0 --epoch_select best \
  --grad_clip "1.0" \
  --kfold 4 \
  --seed 7 \
  --max_lr_head 1e-4 \
  --max_lr_enc 1e-6 \
  --wd_head 1e-4 \
  --wd_enc 1e-4 \
  --dropout 0.1 \
  --subject_regex "^(?P<sid>[^_]+)" \
  --log_root ${LOG_ROOT} \
  --pretrain_max_lr 1e-04 \
  --pretrain_dir ${PRETRAIN_DIR}
  # --freeze_encoder 

# # no-channel embedding use ACPE, no visible, kv only adaptive weight losses norm 1
