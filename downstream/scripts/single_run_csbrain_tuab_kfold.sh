#!/bin/bash
# Set these environment variables
# export PROJECT_ROOT=/path/to/stelar
# export DATA_PATH=/path/to/data
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs
# export PRETRAIN_DIR=/path/to/pretrain
# export LOG_ROOT=./logs

#SBATCH --job-name=csbrain_tuab_
#SBATCH --output=logs/tuab/csbrain_tuab_%j.out
#SBATCH --error=logs/tuab/csbrain_tuab_%j.err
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

# fold -1 (run all)

# ---------- run ----------
srun python downstream/run_downstream_csbrain.py \
  --task TUAB \
  --scheme csbrain \
  --split 4fold \
  --pretrain_ckpt "checkpoints/CSBrain/CSBrain.pth" \
  --tuab_path /projects/EEG-foundation-model/tuh_eeg_abnormal_cross_validation/processed \
  --scale_div 100.0 \
  --devices 0 \
  --batch_size 64 \
  --epochs 50 \
  --head_type all_patch_reps \
  --seq_len 2000 \
  --patch 200 \
  --in_chans 23 \
  --target_chans 23 \
  --scheduler onecycle \
  --max_lr_head 5e-4 \
  --max_lr_enc 1e-4 \
  --wd_head 1e-2 \
  --wd_enc 1e-2 \
  --dropout 0.1 \
  --grad_clip 1.0 \
  --fold 3 \
  --seed 7 \
  --subject_regex "^(?P<sid>[^_]+)" \
  --log_root ${LOG_ROOT} \
  --freeze_encoder
    # 