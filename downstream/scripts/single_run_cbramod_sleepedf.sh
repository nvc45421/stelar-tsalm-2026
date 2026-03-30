#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=cbramod_sleep             # Name of your job
#SBATCH --error=logs/sleep/cbramod_sleep_%j.err    
#SBATCH --output=logs/sleep/cbramod_sleep_%j.out            # Output file (%x for job name, %j for job ID)
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1                  # Request 1 GPU
#SBATCH --time=24:00:00               # Time limit for the job (hh:mm:ss)

# Load your environment/modules
# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

# (optional) faster dataloading on many-core nodes
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd $PROJECT_ROOT


srun python downstream/run_sleep.py \
  --task SLEEPEDF \
  --scheme cbramod \
  --in_chans 2 \
  --transformer crisscross \
  --split 5fold \
  --pretrain_ckpt "checkpoints/CBraMod/pretrained_weights.pth" \
  --sleepedf_path ${DATA_PATH}/sleep_edf_stelar_no_zscore \
  --scale_div 100 \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type eegpt_probe \
  --seq_len 6000 --patch 200 \
  --scheduler onecycle \
  --max_lr_head 5e-4 \
  --max_lr_enc 1e-4 \
  --wd_head 1e-2 \
  --wd_enc 1e-2 \
  --seed 7 \
  --log_root ${LOG_ROOT}
  --freeze_encoder