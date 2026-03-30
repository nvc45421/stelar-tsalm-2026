#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=eegpt_kaggle
#SBATCH --output=logs/kaggle/eegpt_kaggle
#SBATCH --error=logs/kaggle/eegpt_kaggle%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1            # Request 1 GPU
#SBATCH --time=24:00:00           # Max run time (HH:MM:SS)

# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT
# seed 7 42 123

srun python downstream/run_kaggle.py \
  --task KaggleERN \
  --dataset_channel_set KaggleERN \
  --model_channel_set KaggleERN_EEGPT \
  --scheme eegpt \
  --split 5fold \
  --tag large \
  --pretrain_ckpt checkpoints/EEGPT/eegpt_mcae_58chs_4s_large4E.ckpt \
  --kaggle_ern_path /projects/EEG-foundation-model/KaggleERN_final \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type eegpt_probe \
  --seq_len 512 --patch 64 \
  --scale_div 1 \
  --grad_clip 1.0 \
  --seed 7 \
  --log_root ${LOG_ROOT}
  # --freeze_encoder \
