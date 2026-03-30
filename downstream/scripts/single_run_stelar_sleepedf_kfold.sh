#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=sleep_base             # Name of your job
#SBATCH --output=logs/sleep/sleep_base%j.out            # Output file (%x for job name, %j for job ID)
#SBATCH --error=logs/sleep/sleep_base_%j.err    # STDERR
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1                  # Request 1 GPU
#SBATCH --time=24:00:00               # Time limit for the job (hh:mm:ss)
# ------------------ Env ------------------
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT

# seed 7 42 123

# patch = 200, eegpt_probe for base, base, little, base, large, huge
# no vis align, w grad clip, adaptive weight losses norm 1


srun python downstream/run_sleep.py \
  --task SLEEPEDF \
  --scheme stelar_patch_adapt \
  --transformer crisscross \
  --split 5fold \
  --tag base \
  --sleepedf_path ${DATA_PATH}/sleep_edf_stelar_no_zscore \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type eegpt_probe \
  --seq_len 6000 --patch 200 \
  --scale_div 100 \
  --val_ratio 0.1 \
  --seed 123 \
  --version 0 --epoch_select best \
  --grad_clip "1.0" \
  --log_root ${LOG_ROOT} \
  --pretrain_max_lr 1e-04 \
  --pretrain_dir ${PRETRAIN_DIR}
  # --freeze_encoder 

