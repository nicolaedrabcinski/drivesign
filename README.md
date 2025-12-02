# Traffic Sign Detection System 🚦

Multi-architecture traffic sign detection system for master's thesis.

## Project

**Title**: "Semnele care dispar și algoritmul care le reface"  
**University**: Technical University of Moldova (UTM)  
**Group**: SD-241M  
**Author**: Nicolae Drabcinski

## Architectures

Implemented models:
1. **Faster R-CNN ResNet101 FPN** - Baseline architecture
2. **EfficientDet D2** - Fast and efficient
4. **Deformable DETR** - State-of-the-art transformer

## 📊 Dataset

**GTSDB** (German Traffic Sign Detection Benchmark):
- 600 training images (425 train / 81 validation)
- 43 traffic sign classes
- PPM format images
- Bounding box annotations

## Video Inference
```bash
python inference_video.py \
    --input video.mp4 \
    --model outputs/resnet101_fpn/best_model.pth \
    --threshold 0.5
```

## Configuration

Edit `src/config.py`:
- `BATCH_SIZE`: Batch size for training
- `NUM_EPOCHS`: Number of training epochs
- `DEVICE`: 'cuda' or 'cpu'
- `NUM_CLASSES`: Number of classes (43 for GTSDB)

## Features

- Multi-architecture support
- Video inference with detection
- Data augmentation pipeline
- Training visualization
- Model checkpointing
- mAP evaluation
