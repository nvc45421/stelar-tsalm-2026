#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=eegpt_sleep             # Name of your job
#SBATCH --output=logs/sleep/eegpt_sleep_%j.out            # Output file (%x for job name, %j for job ID)
#SBATCH --error=logs/sleep/eegpt_sleep_%j.err    # STDERR
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1                  # Request 1 GPU
#SBATCH --time=1-00:00:00               # Time limit for the job (hh:mm:ss)
# ------------------ Env ------------------
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT

# seed 7 42 123

# no vis align, w grad clip, adaptive weight losses norm 1
srun python downstream/run_sleep.py \
  --task SLEEPEDF \
  --dataset_channel_set SLEEPEDF \
  --model_channel_set SLEEPEDF_EEGPT \
  --scheme eegpt \
  --split 5fold \
  --tag large \
  --sleepedf_path ${DATA_PATH}/sleep_edf_eegpt_no_zscore \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type eegpt_probe \
  --seq_len 7680 --patch 64 \
  --scale_div 100 \
  --val_ratio 0.1 \
  --grad_clip "1.0" \
  --seed 42 \
  --log_root ${LOG_ROOT} \
  --pretrain_ckpt checkpoints/EEGPT/eegpt_mcae_58chs_4s_large4E.ckpt \
  --fold 0
  # --freeze_encoder 
  