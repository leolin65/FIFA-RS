# FIFA-RS: Fine-grained Image-Feature Alignment for Structural Anomaly Reasoning

🚀 Official Implementation 
Canadian AI 2026

## Overview
FIFA-RS is a zero-shot, single-temporal structural anomaly reasoning framework for remote sensing.

Unlike conventional change detection methods requiring bi-temporal image pairs, FIFA-RS operates using only post-event images at inference time.

## Key Idea
- Token-level high-pass adaptation → suppress common bias  
- Image-only 2D spatial high-pass → enhance boundaries  
- Multi-scale fusion → robust dense localization  

## Pipeline
Input Image → CLIP Encoder → Multi-layer Tokens → Adapter (1D + 2D HP) → Similarity → Fusion → Output

## Results
| Source | Target | Pixel AUC | F1 |
|--------|--------|----------|----|
| LEVIR-CD | WHU | 94.91 | 61.60 |

## Installation
conda create -n fifa_rs python=3.10
conda activate fifa_rs
pip install -r requirements.txt

## Quick Start
python test.py --dataset WHU3 --model_name ViT-L-14-336 --img_size 518 --vision_mode clip --levels 6,12,18,24


## Training and Cross-dataset Evaluation

### LEVIR-CD → WHU3

Train on LEVIR and evaluate on WHU3:

```bash
python train.py --dataset LEVIR --training_mode full_shot --text_epoch 5 --image_epoch 20 --save_path ckpt/LEVIR_full_RS --model_name ViT-L-14-336 --img_size 518
python test.py --save_path ckpt/LEVIR_full_RS --dataset WHU3 --model_name ViT-L-14-336 --img_size 518
```

Single-line version:

```bash
python train.py --dataset LEVIR --training_mode full_shot --text_epoch 5 --image_epoch 20 --save_path ckpt/LEVIR_full_RS --model_name ViT-L-14-336 --img_size 518 && python test.py --save_path ckpt/LEVIR_full_RS --dataset WHU3 --model_name ViT-L-14-336 --img_size 518
```

### WHU3 → LEVIR

Train on WHU3 and evaluate on LEVIR:

```bash
python train.py --dataset WHU3 --training_mode full_shot --text_epoch 5 --image_epoch 20 --save_path ckpt/WHU3_full_RS --model_name ViT-L-14-336 --img_size 518
python test.py --save_path ckpt/WHU3_full_RS --dataset LEVIR --model_name ViT-L-14-336 --img_size 518
```

Single-line version:

```bash
python train.py --dataset WHU3 --training_mode full_shot --text_epoch 5 --image_epoch 20 --save_path ckpt/WHU3_full_RS --model_name ViT-L-14-336 --img_size 518 && python test.py --save_path ckpt/WHU3_full_RS --dataset LEVIR --model_name ViT-L-14-336 --img_size 518
```

## Ablation Study

The following commands reproduce the main adapter ablations.

### 1. No Text Adapter

This setting disables the text adapter and keeps only the image-side adaptation branch.

```bash
python train.py --dataset LEVIR-CD --save_path ckpt/ablation_no_text --disable_text_adapter
python test.py --dataset WHU3 --save_path ckpt/ablation_no_text --disable_text_adapter
```

Single-line version:

```bash
python train.py --dataset LEVIR-CD --save_path ckpt/ablation_no_text --disable_text_adapter && python test.py --dataset WHU3 --save_path ckpt/ablation_no_text --disable_text_adapter
```

### 2. No Image Adapter

This setting disables the image adapter and keeps only the text-side adaptation branch.

```bash
python train.py --dataset LEVIR-CD --save_path ckpt/ablation_no_image --disable_image_adapter
python test.py --dataset WHU3 --save_path ckpt/ablation_no_image --disable_image_adapter
```

Single-line version:

```bash
python train.py --dataset LEVIR-CD --save_path ckpt/ablation_no_image --disable_image_adapter && python test.py --dataset WHU3 --save_path ckpt/ablation_no_image --disable_image_adapter
```

### 3. Vanilla CLIP Baseline

This setting disables both the text adapter and the image adapter, corresponding to the vanilla CLIP baseline.

```bash
python test.py --dataset WHU3 --save_path ckpt/vanilla --disable_text_adapter --disable_image_adapter
```


## Dataset
data/
├── LEVIR/
├── WHU/

## Citation
@inproceedings{lin2026fifa,
  title={FIFA-RS: Fine-grained Image-Feature Alignment for Structural Anomaly Reasoning},
  author={Lin, Shih-Chih and others},
  booktitle={Canadian AI Conference},
  year={2026}
}


## Acknowledgement

This work builds upon ideas from prior vision-language anomaly detection frameworks,
particularly AA-CLIP.

We acknowledge the contributions of AA-CLIP in advancing cross-modal alignment
for anomaly detection, which inspired parts of our design in feature adaptation
and multimodal reasoning.
