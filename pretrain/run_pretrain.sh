#!/bin/bash
#SBATCH --job-name=tiny_pretraining
#SBATCH --output=logs/tiny_pretraining_%j.out
#SBATCH --error=logs/tiny_pretraining_%j.err
#SBATCH --partition=A40
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --exclude=node50,node52,node34,node42,node09
# ---- Env ----
set -eo pipefail
mkdir -p logs
source ~/miniconda3/etc/profile.d/conda.sh
conda activate stelar

srun python run_pretrain.py \
  --input_mode pretoken \
  --data_backend lmdb \
  --num_workers 19 \
  --montage 19 \
  --img_c 19 \
  --img_n 30 \
  --patch_size 200 \
  --tag tiny \
  --mask_ratio 0.5 \
  --seed 7 \
  --transformer crisscross \
  --pred_cc \
  --pred_kv_mode global_vis_kv \
  --use_loss_r \
  --use_align_mask \
  --no-use_dynamic_pe \
  --use_channel_embed \
  --rope_time \
  --no-rope_chan \
  --use_skip \
  --max_epochs 30 \
  --batch_size 128 \
  --pretrain_max_lr 1e-4 \
  --log_root ./logs/tueg_subsets/ \
  --train_lmdb /projects/EEG-foundation-model/STELAR/data/pretrain/tueg_subsets/train_90pct \
  --valid_lmdb /projects/EEG-foundation-model/STELAR/data/pretrain/tueg_subsets/val_10pct
  # --pretrain_max_lr 1e-5 \
  # --log_root ./logs/tueg_full/ \
  # --train_lmdb /projects/EEG-foundation-model/STELAR/data/pretrain/tueg_processed_full/train_90pct \
  # --valid_lmdb /projects/EEG-foundation-model/STELAR/data/pretrain/tueg_processed_full/val_10pct