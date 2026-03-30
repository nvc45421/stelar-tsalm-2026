#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=tuab_tiny             # Name of your job
#SBATCH --output=logs/tuab/tuab_tiny_%j.out            # Output file (%x for job name, %j for job ID)
#SBATCH --error=logs/tuab/tuab_tiny_%j.err    # STDERR
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1                  # Request 1 GPU
#SBATCH --time=24:00:00               # Time limit for the job (hh:mm:ss)
# cd downstream_tueg/
# ------------------ Env ------------------
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT


# patch = 200, eegpt_probe for tiny, wo tuab tuev, RV0M1
srun python downstream/run_tuab.py \
  --scheme stelar_patch_adapt \
  --dataset_channel_set TUAB_EEGPT \
  --model_channel_set TUAB \
  --transformer crisscross \
  --tag tiny \
  --tuab_path ${DATA_PATH}/tuab_stelar/processed \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type eegpt_probe \
  --seq_len 2000 --patch 100 \
  --scale_div 100 \
  --version 0 --epoch_select best \
  --seed 123 \
  --log_root ${LOG_ROOT} \
  --pretrain_max_lr 1e-04 \
  --pretrain_dir ${PRETRAIN_DIR}
  # --freeze_encoder 
  # --fold 0 
