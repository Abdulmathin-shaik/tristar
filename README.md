# Anomaly Detection for Manufacturing Parts

## Overview
This project implements anomaly detection to classify manufacturing parts as good or defective using autoencoder-based reconstruction error analysis. The repository contains two separate analysis folders: `metal_plate/` and `black_bracket/`.

## Dataset
Uses the MPDD (Manufacturing Part Defect Dataset) focusing on bracket and metal plate components. Dataset structure:
- `train/good/` - Normal parts for training
- `test/good/` and `test/defect_type/` - Test images with labels

## Models Implemented
- **Autoencoder** - Basic convolutional autoencoder
- **Autoencoder_v2** - Enhanced version with batch normalization
- **ResNetAutoencoder** - Pre-trained ResNet50 encoder with custom decoder
- **DenseNetAutoencoder** - Pre-trained DenseNet121 encoder with custom decoder

## Requirements
```bash
pip install torch torchvision opencv-python scikit-learn matplotlib pillow numpy pandas wandb
```

## Usage

### Basic Training
```bash
python main.py --model_name ResNetAutoencoder --epochs 100 --batch_size 32
```

### With Weights & Biases Logging
```bash
python main.py --model_name Autoencoder_v2 --epochs 50 --wandb
```

### Available Models
- `Autoencoder`
- `Autoencoder_v2` 
- `ResNetAutoencoder`
- `DenseNetAutoencoder`

## Key Features

### Preprocessing
- Image resizing to 512×512
- Normalization to [-1, 1] range
- RGB conversion for consistency

### Training
- MSE loss for reconstruction
- Adam optimizer
- Only normal samples used for training (anomaly detection approach)

### Post-processing
- Gaussian smoothing of error maps
- Precision-recall curve threshold optimization
- Error map visualization with heatmaps

## Results

### Metal Plate
Best performance achieved with **ResNetAutoencoder**:
- **AUROC**: 0.9946
- **Accuracy**: 95%
- **F1-Score**: 0.96 (defective class)

### Black Bracket  
Best performance achieved with **DenseNetAutoencoder**:
- **AUROC**: 0.6124
- **Accuracy**: 49%
- **F1-Score**: 0.31 (defective class)

## File Structure
```
├── main.py              # Main training script
├── train.py             # Training and evaluation functions
├── postprocess.py       # Post-processing pipeline
├── models.py            # Model architectures
├── datasets/
│   └── loader.py        # Dataset loading utilities
└── experiments/         # Saved results and plots
```

## Output
Each experiment generates:
- Training loss plot
- ROC curve
- Classification metrics
- Error map visualizations
- Complete results in JSON format

## PatchCore Comparison
Alternative PatchCore implementation shows mixed results - perfect AUC (1.0) for metal plate but lower accuracy, while black bracket achieves moderate performance (AUC: 0.74). See `patchcore.ipynb` for implementation details.

## Key Parameters
- `--epochs`: Training epochs (default: 30)
- `--lr`: Learning rate (default: 1e-4)
- `--batch_size`: Batch size (default: 32)
- `--save_dir`: Results directory (default: experiments)