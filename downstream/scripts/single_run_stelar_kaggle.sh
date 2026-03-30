#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=kaggle_tiny             # Name of your job
#SBATCH --output=logs/kaggle/stelar_kaggle_tiny%j.out            # Output file (%x for job name, %j for job ID)
#SBATCH --error=logs/kaggle/stelar_kaggle_tiny%j.err    # STDERR
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1                  # Request 1 GPU
#SBATCH --time=24:00:00               # Time limit for the job (hh:mm:ss)

# cd downstream_tueg/
# ------------------ Env ------------------
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT

srun python downstream/run_kaggle.py \
  --task KaggleERN \
  --in_chans 19 \
  --scheme stelar_patch_adapt \
  --transformer crisscross \
  --split 5fold \
  --tag tiny \
  --kaggle_ern_path /projects/EEG-foundation-model/KaggleERN_final \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type eegpt_probe \
  --seq_len 400 --patch 50 \
  --scale_div 1 \
  --rope_time --no-rope_chan --rope_dim_frac 1.0 --rope_interp_time 1.0 --rope_interp_chan 1.0 \
  --no-use_dynamic_pe \
  --use_chan_conv --no-use_time_chan_conv --chan_max_norm 1.0 \
  --version 0 --epoch_select best \
  --grad_clip "1.0" \
  --seed 7 \
  --log_root ${LOG_ROOT} \
  --pretrain_max_lr 1e-04 \
  --pretrain_dir ${PRETRAIN_DIR}
  # --freeze_encoder 