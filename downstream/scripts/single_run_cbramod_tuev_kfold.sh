#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=cbramod
#SBATCH --output=logs/cbramod_tuev_%j.out
#SBATCH --error=logs/cbramod_tuev_%j.err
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
srun python downstream/run_tuev_kfold_test_rotate.py \
  --scheme cbramod_tuev \
  --pretrain_ckpt "checkpoints/CBraMod/pretrained_weights.pth" \
  --tuev_path "${DATA_PATH}/TUEV/processed_cbramod" \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type eegpt_probe \
  --seq_len 1000 \
  --patch 200 \
  --in_chans 16 \
  --target_chans 16 \
  --kfold 4 \
  --grad_clip 1.0 \
  --subject_regex "^(?P<sid>[^_]+)" \
  --seed 7 \
  --log_root ${LOG_ROOT}
