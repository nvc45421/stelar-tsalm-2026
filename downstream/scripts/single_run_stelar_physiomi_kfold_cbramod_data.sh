#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=physiomi_ft
#SBATCH --output=logs/physiomi/physiomi_tiny_%j.out
#SBATCH --error=logs/physiomi/physiomi_tiny_%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1                     # number of GPUs
#SBATCH --time=24:00:00                  # HH:MM:SS
# --------- Env ----------
set -eo pipefail
mkdir -p logs

# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT

echo "=== Job info ==="
echo "SLURM_JOBID: $SLURM_JOB_ID"
echo "HOSTNAME: $(hostname)"
echo "DATE: $(date)"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
nvidia-smi || true
git rev-parse --short HEAD || true

srun python downstream/run_downstream.py \
  --task PhysioMI \
  --scheme stelar_patch_adapt \
  --transformer crisscross \
  --tag tiny \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type eegpt_probe \
  --seq_len 800 \
  --patch 50 \
  --dataset_channel_set PhysioMI \
  --model_channel_set PhysioMI \
  --rope_time --no-rope_chan --rope_dim_frac 1.0 --rope_interp_time 1.0 --rope_interp_chan 1.0 \
  --no-use_dynamic_pe \
  --use_chan_conv --no-use_time_chan_conv\
  --version 0 --epoch_select best \
  --physiomi_path "${DATA_PATH}/PhysioMI/processed_cbramod" \
  --scale_div 100.0 \
  --grad_clip "1.0" \
  --max_lr_head 5e-4 \
  --max_lr_enc 5e-5 \
  --wd_head 1e-2 \
  --wd_enc 1e-2 \
  --dropout 0.5 \
  --seed 7 \
  --no-resume \
  --no-skip_completed_folds \
  --log_root ${LOG_ROOT} \
  --pretrain_max_lr 1e-04 \
  --pretrain_dir ${PRETRAIN_DIR}
  # --freeze_encoder 
