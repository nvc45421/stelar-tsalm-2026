#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=csbrain_kaggle
#SBATCH --output=logs/kaggle/csbrain_kaggle%j.out
#SBATCH --error=logs/kaggle/csbrain_kaggle%j.err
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
  --task KaggleERN \
  --in_chans 19 \
  --scheme csbrain \
  --split 5fold \
  --pretrain_ckpt "checkpoints/CSBrain/CSBrain.pth" \
  --kaggle_ern_path /projects/EEG-foundation-model/KaggleERN_final/processed \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --seq_len 400 --patch 200 \
  --head_type all_patch_reps \
  --dropout 0.5 \
  --scheduler onecycle \
  --max_lr_head 0.0005 \
  --max_lr_enc 0.0001 \
  --wd_head 0.01 \
  --wd_enc 0.01 \
  --grad_clip 1.0 \
  --seed 7 \
  --log_root ${LOG_ROOT}
  --freeze_encoder
  
