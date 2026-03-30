#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data

#SBATCH --job-name=labram_tuev_
#SBATCH --output=logs/tuev/labram_tuev_%j.out
#SBATCH --error=logs/tuev/labram_tuev_%j.err
#SBATCH --partition=YOUR_PARTITION
#SBATCH --gres=gpu:1            # Request 1 GPU
#SBATCH --time=24:00:00           # Max run time (HH:MM:SS)

# Load your environment/modules
# source $CONDA_PREFIX/etc/profile.d/conda.sh  # Adjust to your conda installation
conda activate stelar

cd $PROJECT_ROOT


# ---------- run (LaBraM, TUEV K-fold) ----------
srun python downstream/run_downstream.py \
  --task TUEV \
  --scheme labram \
  --pretrain_ckpt checkpoints/LaBraM/labram-base.pth \
  --tuev_path "${DATA_PATH}/TUEV/processed_cbramod" \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type flatten \
  --seq_len 1000 \
  --patch 200 \
  --dataset_channel_set TUEV_16\
  --model_channel_set TUEV \
  --log_root "./logs/labram_grad_clip/" \
  --kfold 4 \
  --grad_clip 1.0 \
  --subject_regex "^(?P<sid>[^_]+)" \
  --labram_model labram_base_patch200_200 \
  --labram_handle_remainder pad \
  --seed 42 
  # --freeze_encoder
