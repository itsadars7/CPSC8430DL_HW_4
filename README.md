# CPSC8430DL_HW_4
# Adarsha Neupane


## Overview
This project contains implementations of **DCGAN**, **WGAN-GP**, and **ACGAN** trained on the CIFAR-10 dataset:


All models generate 64×64 RGB images, and CIFAR-10 images are automatically resized to 64×64 during loading.

## File Submitted
- **`train_gans.py`** – Python implementation of all three GAN models.
- **`submit.sh`** – Shell script to run the GAN training code (train_gans.py). 
- **`compute_metrics.py `** – Computation of Inception Score (IS) and Frechet Inception Distance (FID) metrics for generated images from all 3 models against real CIFAR-10 images.

## Training
Any/All of the three GAN models can be trained by:
### 1. Training using Python as:
**Train DCGAN**
```bash
python train_gans.py --model dcgan --epochs 20
```
**Train WGAN-GP**
```bash
python train_gans.py --model wgangp --epochs 20
```

**Train ACGAN**
```bash
python train_gans.py --model acgan --epochs 20
```

**Optional arguments**
```bash
--batch        Batch size (default 128)
--nz           Latent noise dimension (default 100)
--lr           Learning rate (default 2e-4)
--out          Output directory (default ./outputs)
--device       "cuda" or "cpu"
--seed         Random seed
```
Example implementation:
```bash
python train_gans.py --model acgan --epochs 30 --batch 256 --nz 100 --lr 0.0002 --seed 52 
```

### 2. Training on HPC using submit.sh as:
**Run DCGAN**
```bash
sbatch submit.sh --model dcgan
```

**Run WGAN-GP**
```bash
sbatch submit.sh --model wgangp
```

**Run ACGAN**
```bash
sbatch submit.sh --model acgan
```

## Results

All models were evaluated using 1000 generated images per model and compared against CIFAR-10 real images using:
1. Inception Score (IS)
2. Frechet Inception Distance (FID)

| Model      | Inception Score (↑) | FID (↓)        |
|------------|----------------------|----------------|
| **DCGAN**  | **5.05 ± 0.48**      | **102.59**     |
| **WGAN-GP** | 3.75 ± 0.23          | 131.18         |
| **ACGAN**  | 2.35 ± 0.09          | 311.11         |

## Running the Code

Ensure dependencies are installed:
```bash
pip install torch torchvision numpy