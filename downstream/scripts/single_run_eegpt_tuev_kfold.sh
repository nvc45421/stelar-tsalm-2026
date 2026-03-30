#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=eegpt_tuev
#SBATCH --output=logs/tuev/eegpt_tuev_%j.out
#SBATCH --error=logs/tuev/eegpt_tuev_%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1         # Request 1 GPU
#SBATCH --time=24:00:00           # Max run time (HH:MM:SS)

# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT

# Subject-wise K-fold CV (K=4). Train/val come from train/, test is fixed eval/.
# subject_regex extracts the subject ID from each pickle filename's stem: ^SUBJECT_...
# seed 7 42 123
srun python downstream/run_tuev.py \
  --scheme eegpt_tuev \
  --dataset_channel_set TUEV_EEGPT \
  --model_channel_set TUEV_EEGPT \
  --tag large \
  --pretrain_ckpt checkpoints/EEGPT/eegpt_mcae_58chs_4s_large4E.ckpt \
  --log_root ${LOG_ROOT} \
  --tuev_path "${DATA_PATH}/TUEV/processed_stelar"  \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type eegpt_probe \
  --seq_len 1000 \
  --patch 64 \
  --kfold 4 \
  --grad_clip 1.0 \
  --subject_regex "^(?P<sid>[^_]+)" \
  --seed 7 
  # --freeze_encoder
  # --use_chan_conv --no-use_time_chan_conv --chan_max_norm 1.0 --conv_kernel_time 55 --conv_dropout 0.8 \
  # --pretrain_ckpt checkpoints/EEGPT/eegpt_mcae_58chs_4s_large4E.ckpt \
  # --log_root ${LOG_ROOT}
  # --task TUEV \