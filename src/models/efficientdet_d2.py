"""
EfficientDet D2 model - FIXED for OmegaConf
"""
import torch
import torch.nn as nn

try:
    from effdet import get_efficientdet_config, EfficientDet, DetBenchTrain
    from effdet.efficientdet import HeadNet
    EFFDET_AVAILABLE = True
except ImportError:
    EFFDET_AVAILABLE = False
    print("⚠️  effdet not installed. Run: pip install effdet")

def create_model(num_classes, image_size=512, pretrained=True):
    """
    Create EfficientDet D2 model
    
    Args:
        num_classes: Number of classes (including background)
        image_size: Image size (will be converted to tuple)
        pretrained: Use pretrained backbone
    """
    if not EFFDET_AVAILABLE:
        raise ImportError("effdet package is required. Install with: pip install effdet timm")
    
    # Get base config
    config = get_efficientdet_config('tf_efficientdet_d2')
    
    # Convert to mutable dict to modify
    from omegaconf import OmegaConf
    config_dict = OmegaConf.to_container(config, resolve=True)
    
    # Modify config
    config_dict['num_classes'] = num_classes
    
    # Fix image_size format
    if isinstance(image_size, int):
        config_dict['image_size'] = (image_size, image_size)
    else:
        config_dict['image_size'] = image_size
    
    # Convert back to OmegaConf
    config = OmegaConf.create(config_dict)
    
    # Create model with pretrained backbone
    net = EfficientDet(config, pretrained_backbone=pretrained)
    
    # Replace classification head for our number of classes
    net.class_net = HeadNet(
        config,
        num_outputs=num_classes,
    )
    
    # Wrap in training bench
    model = DetBenchTrain(net, config)
    
    return model
