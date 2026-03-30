#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=labram_kaggle             # Name of your job
#SBATCH --output=logs/kaggle/labram_kaggle%j.out            # Output file (%x for job name, %j for job ID)
#SBATCH --error=logs/kaggle/labram_kaggle%j.err    # STDERR
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1                  # Request 1 GPU
#SBATCH --time=24:00:00               # Time limit for the job (hh:mm:ss)

# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT

srun python downstream/run_kaggle.py \
  --task KaggleERN \
  --scheme labram \
  --in_chans 19 \
  --split 5fold \
  --tag base \
  --pretrain_ckpt checkpoints/LaBraM/labram-base.pth \
  --kaggle_ern_path /projects/EEG-foundation-model/KaggleERN_final \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --grad_clip 1.0 \
  --head_type flatten \
  --no-use_dynamic_pe \
  --use_chan_conv \
  --seq_len 400 --patch 200 \
  --seed 42 \
  --log_root ${LOG_ROOT} \
  --freeze_encoder
