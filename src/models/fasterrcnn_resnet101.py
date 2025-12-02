"""
Faster RCNN with ResNet101 backbone
"""
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def create_model(num_classes, pretrained=True, coco_model=False):
    """
    Create Faster RCNN model with ResNet101 FPN backbone
    """
    # Load pretrained ResNet101 FPN backbone
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
    
    backbone = resnet_fpn_backbone(
        backbone_name='resnet101',
        weights='IMAGENET1K_V1' if pretrained else None,
        trainable_layers=5
    )
    
    # Create Faster RCNN model
    model = FasterRCNN(
        backbone,
        num_classes=91,  # COCO classes initially
    )
    
    # Replace the classifier head for custom number of classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model