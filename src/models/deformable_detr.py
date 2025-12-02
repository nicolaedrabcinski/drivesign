"""
Deformable DETR model
"""
import torch

try:
    from transformers import DeformableDetrForObjectDetection, DeformableDetrImageProcessor
    DETR_AVAILABLE = True
except ImportError:
    DETR_AVAILABLE = False
    print("⚠️  transformers not installed. Run: pip install transformers")

def create_model(num_classes, pretrained=True):
    """
    Create Deformable DETR model
    """
    if not DETR_AVAILABLE:
        raise ImportError("transformers package required. Install with: pip install transformers")
    
    if pretrained:
        model = DeformableDetrForObjectDetection.from_pretrained(
            "SenseTime/deformable-detr",
            num_labels=num_classes,
            ignore_mismatched_sizes=True
        )
    else:
        from transformers import DeformableDetrConfig
        config = DeformableDetrConfig(num_labels=num_classes)
        model = DeformableDetrForObjectDetection(config)
    
    return model

def create_image_processor():
    """Create image processor for DETR"""
    if not DETR_AVAILABLE:
        raise ImportError("transformers package required")
    
    return DeformableDetrImageProcessor.from_pretrained("SenseTime/deformable-detr")