#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=cbramod_physiomi
#SBATCH --output=logs/cbramod_physiomi%j.out
#SBATCH --error=logs/cbramod_physiomi%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1           # Request 1 GPU
#SBATCH --time=1-00:00:00           # Max run time (HH:MM:SS)

# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

# (optional) faster dataloading on many-core nodes
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd $PROJECT_ROOT

# ---------- run ----------
srun python downstream/run_downstream.py \
  --task PhysioMI \
  --in_chans 64 \
  --scheme cbramod \
  --pretrain_ckpt "checkpoints/CBraMod/pretrained_weights.pth" \
  --physiomi_path "${DATA_PATH}/PhysioMI/processed_cbramod" \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type all_patch_reps \
  --seq_len 800 \
  --patch 200 \
  --seed 7 \
  --log_root ${LOG_ROOT}
  --freeze_encoder

  # seed 7 42 123
