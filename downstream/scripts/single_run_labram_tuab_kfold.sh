#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=labram_tuab
#SBATCH --output=logs/tuab/labram_tuab%j.out
#SBATCH --error=logs/tuab/labram_tuab%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1            # Request 1 GPU
#SBATCH --time=24:00:00           # Max run time (HH:MM:SS)

# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT


# ---------- run (LaBraM, TUEV K-fold) ----------
srun python downstream/run_tuab.py \
  --scheme labram \
  --split 4fold \
  --pretrain_ckpt checkpoints/LaBraM/labram-base.pth \
  --tuab_path ${DATA_PATH}/tuab_stelar/processed \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type flatten \
  --seq_len 2000 \
  --patch 200 \
  --dataset_channel_set TUAB_EEGPT \
  --log_root ${LOG_ROOT} \
  --grad_clip 1.0 \
  --seed 123 \
  --freeze_encoder
    # --fold 0 \