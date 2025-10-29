# U-Net Training on METADATA (BUSI) Dataset

## Overview

This is an adapted U-Net implementation for training on the METADATA (BUSI) breast ultrasound dataset - the same dataset used in the MOFO project for model comparison.

## Dataset

- **Source**: METADATA.zip (BUSI - Breast Ultrasound Images)
- **Total samples**: 589
- **Training**: 412 samples
- **Validation**: 88 samples
- **Test**: 89 samples
- **Task**: Breast tumor segmentation

**Note**: The dataset is stored in the MOFO project folder and shared between both models.

## Model Comparison

Training the same dataset on two different architectures:

| Model | Framework | Parameters | Architecture |
|-------|-----------|------------|--------------|
| **MOFO** | PyTorch | ~43M | Multi-organ foundation model with task prompts |
| **U-Net** | Keras/TensorFlow | ~31M | Classic encoder-decoder for segmentation |

## Files

### Training
- `train_metadata.py` - Main training script for METADATA dataset
- `data_metadata.py` - Data loader for METADATA dataset
- `model.py` - Original U-Net architecture
- `main.py` - Original training script (membrane dataset)

### Original U-Net
- `data.py` - Original data loading utilities
- `dataPrepare.ipynb` - Data preparation notebook
- `trainUnet.ipynb` - Training notebook

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv unet_env
.\unet_env\Scripts\activate  # Windows
# source unet_env/bin/activate  # Linux/Mac

# Install dependencies
pip install tensorflow keras pillow numpy scikit-image
```

### 2. Train on METADATA Dataset

```bash
python train_metadata.py
```

**Training time estimate:**
- CPU: ~3-4 hours for 50 epochs
- GPU: ~20-30 minutes for 50 epochs

### 3. Results

Models saved to `output_metadata/`:
- `unet_metadata_best.hdf5` - Best model (lowest validation loss)
- `unet_metadata_final.hdf5` - Final model after all epochs
- `training_history.npy` - Training metrics

## Configuration

Edit `train_metadata.py` to change:

```python
BATCH_SIZE = 8          # Reduce if out of memory
EPOCHS = 50             # Number of training epochs
INPUT_SIZE = (256, 256, 1)  # Image size
LEARNING_RATE = 1e-4    # Learning rate
```

## Expected Results

After 50 epochs:
- **Validation Accuracy**: 0.95-0.97
- **Validation Dice Score**: 0.75-0.85
- **Comparable to MOFO**: Similar or slightly lower Dice score

## Data Augmentation

Applied during training:
- Rotation: ±20°
- Width/Height shift: ±10%
- Shear: ±10%
- Zoom: ±10%
- Horizontal flip
- No vertical flip (preserves anatomical orientation)

## Model Architecture

Classic U-Net:
- **Encoder**: 4 downsampling blocks (64→128→256→512→1024)
- **Decoder**: 4 upsampling blocks (512→256→128→64)
- **Skip connections**: Concatenate encoder and decoder features
- **Output**: Single channel sigmoid (binary mask)
- **Loss**: Binary cross-entropy
- **Optimizer**: Adam

## Comparison with MOFO

### Advantages of U-Net:
✓ Simpler architecture  
✓ Faster training  
✓ Less memory required  
✓ Well-established for medical imaging  

### Advantages of MOFO:
✓ Multi-organ capability  
✓ Task prompts for flexibility  
✓ Anatomical prior knowledge  
✓ State-of-the-art transformer backbone  

## References

- Original U-Net: [arxiv.org/abs/1505.04597](https://arxiv.org/abs/1505.04597)
- BUSI Dataset: [Kaggle BUSI](https://www.kaggle.com/datasets/subhajournal/busi-breast-ultrasound-images-dataset)
- Original code: [github.com/zhixuhao/unet](https://github.com/zhixuhao/unet)

---

**Setup Date**: October 29, 2025  
**Dataset**: METADATA (BUSI Breast Ultrasound)  
**Purpose**: Model comparison with MOFO

