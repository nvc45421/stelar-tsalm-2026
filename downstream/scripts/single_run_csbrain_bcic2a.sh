#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=csbrain_bcic2a_
#SBATCH --output=logs/csbrain_bcic2a_%j.out
#SBATCH --error=logs/csbrain_bcic2a_%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1            # Request 1 GPU
#SBATCH --time=24:00:00           # Max run time (HH:MM:SS)

# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

# (optional) faster dataloading on many-core nodes
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd $PROJECT_ROOT

srun python downstream/run_downstream_csbrain.py \
  --task BCIC2a \
  --scheme csbrain \
  --split loso \
  --pretrain_ckpt "checkpoints/CSBrain/CSBrain.pth" \
  --bcic2a_path ${DATA_PATH}/BCIC2a_processed/cbramod \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 100 \
  --head_type all_patch_reps \
  --dropout 0.3 \
  --seq_len 800 \
  --patch 200 \
  --scheduler onecycle \
  --max_lr_head 5e-4 \
  --max_lr_enc 1e-4 \
  --wd_head 1e-2 \
  --wd_enc 1e-2 \
  --seed 42 \
  --log_root ${LOG_ROOT}
  --freeze_encoder
