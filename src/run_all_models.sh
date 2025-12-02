#!/bin/bash

echo "Training all models..."

# Faster RCNN ResNet101
echo "=== Training ResNet101 ==="
python train_resnet101.py

# EfficientDet
echo "=== Training EfficientDet ==="
python train_efficientdet.py

# Deformable DETR
echo "=== Training Deformable DETR ==="
python train_deformable_detr.py

echo "✅ All models trained!"