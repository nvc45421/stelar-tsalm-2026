#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=csbrain_sleep             # Name of your job
#SBATCH --output=csbrain_sleep_%j.out            # Output file (%x for job name, %j for job ID)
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


srun python downstream/run_downstream_csbrain.py \
  --task SLEEPEDF \
  --scheme csbrain \
  --in_chans 2 \
  --transformer crisscross \
  --split 5fold \
  --pretrain_ckpt "checkpoints/CSBrain/CSBrain.pth" \
  --sleepedf_path ${DATA_PATH}/sleep_edf_stelar_no_zscore \
  --scale_div 100 \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type all_patch_reps \
  --seq_len 6000 --patch 200 \
  --scheduler onecycle \
  --max_lr_head 5e-4 \
  --max_lr_enc 1e-4 \
  --wd_head 1e-2 \
  --wd_enc 1e-2 \
  --seed 123 \
  --log_root ${LOG_ROOT}
  # --freeze_encoder