#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=csbrain_tuev_
#SBATCH --output=logs/tuev/csbrain_tuev_%j.out
#SBATCH --error=logs/tuev/csbrain_tuev_%j.err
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
srun python downstream/run_downstream_csbrain.py \
  --task TUEV \
  --scheme csbrain_tuev \
  --kfold 4 \
  --no-load_pretrained \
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
  --scheduler onecycle \
  --max_lr_head 5e-4 \
  --max_lr_enc 1e-4 \
  --wd_head 1e-2 \
  --wd_enc 1e-2 \
  --dropout 0.1 \
  --grad_clip 1.0 \
  --subject_regex "^(?P<sid>[^_]+)" \
  --seed 7 \
  --log_root ${LOG_ROOT}