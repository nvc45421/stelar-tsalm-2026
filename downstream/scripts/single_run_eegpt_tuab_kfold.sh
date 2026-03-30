#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=eegpt_tuab             # Name of your job
#SBATCH --output=logs/tuab/eegpt_tuab%j.out            # Output file (%x for job name, %j for job ID)
#SBATCH --error=logs/tuab/eegpt_tuab%j.err    # STDERR
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1                  # Request 1 GPU
#SBATCH --time=24:00:00               # Time limit for the job (hh:mm:ss)
# cd downstream_tueg/
# ------------------ Env ------------------
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT


# patch = 200, eegpt_probe for base, wo tuab tuev, RV0M1
srun python downstream/test_tuab_eegpt.py \
  --scheme eegpt \
  --tag large \
  --dataset_channel_set TUAB_EEGPT \
  --model_channel_set TUAB_EEGPT \
  --pretrain_ckpt checkpoints/EEGPT/eegpt_mcae_58chs_4s_large4E.ckpt \
  --tuab_path ${DATA_PATH}/tuab_stelar/processed \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type eegpt_probe \
  --seq_len 2000 --patch 64 \
  --scale_div 100 \
  --seed 123 \
  --grad_clip 1.0 \
  --log_root ${LOG_ROOT} \
  --freeze_encoder 
  # --fold 0

