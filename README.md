# stelar-tsalm-2026

## Table of Contents

- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Pretraining](#pretraining)
- [Downstream Tasks](#downstream-tasks)
- [Project Structure](#project-structure)

## Installation

### Prerequisites

- Conda (Miniconda or Anaconda)
- GPU with CUDA 11.8+ (recommended)

### Setup Conda Environment

```bash
conda env create -f environment.yml
conda activate stelar
```

## Data Preparation

### Directory Structure

Set up your data directories:

```bash
export DATA_PATH=/path/to/your/data  # Set this to your data location
export PROJECT_ROOT=$(pwd)
```

### Preprocessing: Two Paths

This project supports two types of data preprocessing:

1. **Pretraining Data Preprocessing** - For preparing large-scale EEG data (e.g., TUEG) for self-supervised pretraining
2. **Downstream Task Preprocessing** - For preparing specific downstream task datasets (BCIC2a, FACED, TUAB, etc.)

#### Pretraining Data Preprocessing

Prepare large-scale EEG datasets for pretraining:

```bash
cd $PROJECT_ROOT/preprocessing/pretrain

# Example: Prepare TUEG dataset subsets for pretraining

python prepare_pretrain_tueg_subset.py \
  --in-root $DATA_PATH/tuh_eeg_seperated \
  --datasets tuh_eeg_artifact,tuh_eeg_epilepsy,tuh_eeg_seizure,tuh_eeg_slowing \
  --allowed-montages 01_tcp_ar \
  --out-lmdb-train $DATA_PATH/STELAR/data/pretrain/train_90pct \
  --out-lmdb-val   $DATA_PATH/STELAR/data/pretrain/val_10pct \
  --fraction-train 0.90 --fraction-val 0.10 --split-seed 12345 \
  --fs 200 --l-freq 0.3 --h-freq 75 --mains 60 \
  --window-sec 30 --edge-trim-sec 60 --min-len-sec 300 \
  --amp-max 100 --dtype float32 --workers 8 

# This creates preprocessed data in LMDB format for efficient loading
```

#### Downstream Task Preprocessing

Prepare datasets for downstream task fine-tuning:

```bash
cd $PROJECT_ROOT/preprocessing/downstream

# BCIC2a
python prepare_bcic2a_stelar.py 

# FACED
python prepare_face_stelar.py 

# TUAB
python prepare_tuab.py 

# TUEV
python prepare_tuev_cbramod.py 

# KaggleERN
python preprocessing_kaggle.py

# PhysioMI
python prepare_physiomi.py

# SleepEDF
python prepare_sleepedf.py
```

## Pretraining

### Quick Start

Run a simple pretraining experiment:

```bash
cd $PROJECT_ROOT/pretrain

# Configure environment variables (optional)
export LOG_ROOT=./logs
export PRETRAIN_DIR=$(pwd)

# Run pretraining (CPU/single GPU)
python run_pretrain.py \
  --input_mode pretoken \
  --data_backend lmdb \
  --tag tiny \
  --mask_ratio 0.5 \
  --max_epochs 30 
```

### Using SLURM (HPC Clusters)

For cluster execution with SLURM:

```bash
cd $PROJECT_ROOT/pretrain
sbatch run_pretrain.sh
```

Edit `run_pretrain.sh` to customize:
- `--partition=YOUR_PARTITION`: Set your SLURM partition
- `--gres=gpu:N`: Number of GPUs
- `--time=HH:MM:SS`: Job time limit

### Pretraining Parameters

Key parameters:

- `--input_mode`: Data input format (`pretoken`, `raw`)
- `--tag`: Experiment tag (used in logging)
- `--mask_ratio`: Masking ratio (0.0-1.0)
- `--transformer`: Transformer type (`standard`, `crisscross`)
- `--max_epochs`: Number of training epochs
- `--batch_size`: Batch size
- `--seed`: Random seed for reproducibility

See `pretrain/run_pretrain.py` for all available options.

## Downstream Tasks

### Supported Datasets

- BCIC2a: Motor imagery competition
- FACED: Facial expression recognition
- Kaggle ERP: Event-related potentials
- PhysioMI: PhysioNet imagination
- SleepEDF: Sleep staging
- TUAB: Brain activity abnormality
- TUEV: Brain activity variability

### Running Downstream Tasks

#### Option 1: Direct Python Script

```bash
cd $PROJECT_ROOT

# Set environment variables
export PROJECT_ROOT=$(pwd)
export DATA_PATH=/path/to/your/data
export LOG_ROOT=./logs
export PRETRAIN_DIR=/path/to/pretrain/checkpoints

# Run downstream task
python downstream/run_downstream.py \
  --task BCIC2a \
  --scheme stelar_patch_adapt \
  --split loso \
  --pretrain_ckpt checkpoints/model.pth \
  --bcic2a_path $DATA_PATH/BCIC2a_processed/stelar \
  --batch_size 64 \
  --epochs 100 \
  --seed 123 \
  --log_root $LOG_ROOT
```

#### Option 2: Using SLURM Scripts

Pre-configured scripts are available in `downstream/scripts/`:

```bash
# Example: STELAR on FACED
cd $PROJECT_ROOT

# Edit the script to set environment variables
export PROJECT_ROOT=$(pwd)
export DATA_PATH=/path/to/data
export LOG_ROOT=./logs

# Submit job
sbatch downstream/scripts/single_run_stelar_faced.sh

# Other available models/datasets:
# downstream/scripts/single_run_stelar_*.sh (STELAR)
# downstream/scripts/single_run_cbramod_*.sh (CBraMod)
# downstream/scripts/single_run_csbrain_*.sh (CSBrain)
# downstream/scripts/single_run_eegpt_*.sh (EEGPT)
# downstream/scripts/single_run_labram_*.sh (LaBraM)
```

### Downstream Task Parameters

Common parameters:

- `--task`: Dataset name (BCIC2a, FACED, TUAB, TUEV, KAGGLE, PHYSIOMI, SLEEPEDF)
- `--scheme`: Model backbone (stelar_patch_adapt, stelar, cbramod, csbrain, eegpt, labram)
- `--pretrain_ckpt`: Path to pretrained checkpoint
- `--split`: Evaluation split (loso, kfold, etc.)
- `--batch_size`: Batch size
- `--epochs`: Number of epochs
- `--seed`: Random seed

## Project Structure

```
.
├── README.md                    # This file
├── environment.yml              # Conda dependency specification
├── LICENSE                      # License file
│
├── preprocessing/               # Data preprocessing scripts
│   ├── downstream/             # Downstream task preprocessing
│   │   ├── bcic2a_dataset.py
│   │   ├── faced_dataset.py
│   │   ├── tuab_dataset.py
│   │   └── ...
│   └── pretrain/               # Pretraining data preprocessing
│
├── pretrain/                    # Pretraining code
│   ├── run_pretrain.py         # Main pretraining script
│   ├── run_pretrain.sh         # SLURM submission script
│   ├── pretrain_engine.py      # Original training loop
│   ├── pretrain_engine_w_mtpe_gb.py  # MTPE_GB training loop
│   └── pretrain_modeling.py    # Model definitions
│
└── downstream/                  # Downstream task code
    ├── run_downstream.py       # Main downstream script
    ├── run_*.py                # Task-specific runners
    ├── scripts/                # SLURM submission scripts
    │   ├── single_run_cbramod_*.sh
    │   ├── single_run_csbrain_*.sh
    │   ├── single_run_eegpt_*.sh
    │   └── ...
    ├── backbones/              # Model architectures
    │   ├── cbramod.py
    │   ├── csbrain.py
    │   ├── eegpt.py
    │   ├── labram.py
    │   └── stelar.py
    ├── datasets/               # Dataset loaders
    ├── modules/                # Training modules
    └── utils/                  # Utilities
```

## Usage Examples

### Complete Workflow (Pretraining → Fine-tuning)

Step-by-step guide from raw data to trained model:

```bash
# 1. Setup environment
export PROJECT_ROOT=$(pwd)
export DATA_PATH=/mnt/data
export LOG_ROOT=$PROJECT_ROOT/logs
export PRETRAIN_DIR=$LOG_ROOT/pretrain
conda activate stelar

# 2a. Preprocess pretraining dataset (TUEG)
cd $PROJECT_ROOT/preprocessing/pretrain
python prepare_pretrain_tueg_train_val.py \
  --in-root $DATA_PATH/tueg_raw \
  --force-rewrite-config \
  --pretrain-split \
  --train-out-lmdb $DATA_PATH/tueg_processed/train \
  --val-out-lmdb $DATA_PATH/tueg_processed/val \
  --train-fraction 0.9 \
  --val-fraction 0.1 \
  --workers 32 \
  --n-jobs 1

# 2b. Preprocess downstream dataset (BCIC2a)
cd $PROJECT_ROOT/preprocessing/downstream
python prepare_bcic2a_stelar.py \
  --root_dir $DATA_PATH/BCIC2A_mat \
  --out_db $DATA_PATH/BCIC2a_processed \
  --norm minmax \
  --band_low 0.3 \
  --band_high 50 \
  --t_start 2 \
  --window_sec 4 \
  --resample_hz 200

# 3. Pretrain model on TUEG
cd $PROJECT_ROOT/pretrain
python run_pretrain.py \
  --input_mode pretoken \
  --data_backend lmdb \
  --tag my_model_v1 \
  --mask_ratio 0.5 \
  --max_epochs 50 \
  --batch_size 64 \
  --log_root $PRETRAIN_DIR

# 4. Fine-tune on downstream task (BCIC2a)
cd $PROJECT_ROOT
python downstream/run_downstream.py \
  --task BCIC2a \
  --scheme stelar_patch_adapt \
  --pretrain_ckpt $PRETRAIN_DIR/my_model_v1/best.ckpt \
  --bcic2a_path $DATA_PATH/BCIC2a_processed/stelar \
  --epochs 100 \
  --batch_size 64 \
  --log_root $LOG_ROOT/downstream
```

### Quick Start: Downstream Task Only (with Pretrained Checkpoint)

If you have a pretrained checkpoint, skip pretraining:

```bash
export PROJECT_ROOT=$(pwd)
export DATA_PATH=/mnt/data
export LOG_ROOT=$PROJECT_ROOT/logs
conda activate stelar

# 1. Preprocess downstream dataset
cd $PROJECT_ROOT/preprocessing/downstream
python prepare_bcic2a_stelar.py \
  --root_dir $DATA_PATH/BCIC2A_mat \
  --out_db $DATA_PATH/BCIC2a_processed \
  --norm minmax \
  --band_low 0.3 \
  --band_high 50 \
  --t_start 2 \
  --window_sec 4 \
  --resample_hz 200

# 2. Fine-tune with existing pretrained model
cd $PROJECT_ROOT
python downstream/run_downstream.py \
  --task BCIC2a \
  --scheme stelar_patch_adapt \
  --pretrain_ckpt checkpoints/pretrained_model.pth \
  --bcic2a_path $DATA_PATH/BCIC2a_processed/stelar \
  --epochs 100 \
  --batch_size 64 \
  --log_root $LOG_ROOT/downstream
```

### Running on HPC Cluster with SLURM

```bash
# Configure environment variables
export PROJECT_ROOT=/home/user/stelar
export DATA_PATH=/storage/eeg_data
export LOG_ROOT=$PROJECT_ROOT/logs

# Submit downstream task
cd $PROJECT_ROOT
sbatch downstream/scripts/single_run_stelar_faced.sh
```

## Configuration

### Environment Variables

Key environment variables to set before running scripts:

- `PROJECT_ROOT`: Root directory of the project
- `DATA_PATH`: Directory containing preprocessed datasets
- `LOG_ROOT`: Directory for saving logs and checkpoints
- `PRETRAIN_DIR`: Directory containing pretrained model checkpoints

### SLURM Settings

For cluster users, edit the SLURM directives in scripts:

```bash
#SBATCH --partition=YOUR_PARTITION  # Your GPU partition
#SBATCH --gres=gpu:1               # Number of GPUs
#SBATCH --time=24:00:00            # Time limit
```

## Citation

If you use this code in your research, please cite the paper.

## License

See [LICENSE](LICENSE) for details.