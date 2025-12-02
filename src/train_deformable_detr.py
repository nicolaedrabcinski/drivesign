"""
Train Deformable DETR
"""
import torch
from pathlib import Path
import numpy as np
from PIL import Image

try:
    from transformers import DeformableDetrForObjectDetection, DeformableDetrImageProcessor
    DETR_AVAILABLE = True
except ImportError:
    DETR_AVAILABLE = False

from config import DEVICE, NUM_CLASSES, NUM_WORKERS, OUT_DIR
from custom_utils import Averager

# Configuration
NUM_EPOCHS = 200
BATCH_SIZE = 4  # DETR is memory intensive
MODEL_NAME = 'deformable_detr'

class DETRDataset(torch.utils.data.Dataset):
    """Dataset wrapper for DETR"""
    def __init__(self, base_dataset, image_processor):
        self.base_dataset = base_dataset
        self.image_processor = image_processor
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        # Get original data
        img_tensor, target = self.base_dataset[idx]
        
        # Convert tensor to PIL Image
        img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
        img_np = (img_np * 255).astype(np.uint8)
        image = Image.fromarray(img_np)
        
        # Prepare annotations in COCO format
        annotations = {
            'image_id': target['image_id'].item(),
            'annotations': [
                {
                    'bbox': box.tolist(),
                    'category_id': label.item(),
                    'area': area.item(),
                    'iscrowd': 0
                }
                for box, label, area in zip(
                    target['boxes'], 
                    target['labels'], 
                    target['area']
                )
            ]
        }
        
        # Process with DETR processor
        encoding = self.image_processor(
            images=image,
            annotations=annotations,
            return_tensors="pt"
        )
        
        # Remove batch dimension
        encoding = {k: v.squeeze(0) for k, v in encoding.items()}
        
        return encoding

def collate_fn(batch):
    """Custom collate function for DETR"""
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    labels = [item['labels'] for item in batch]
    
    return {
        'pixel_values': pixel_values,
        'labels': labels
    }

if __name__ == '__main__':
    if not DETR_AVAILABLE:
        print("❌ transformers not available. Install with: pip install transformers")
        exit(1)
    
    print(f"\n{'='*80}")
    print(f"Training Deformable DETR")
    print(f"{'='*80}\n")
    
    # Create image processor
    from models.deformable_detr import create_image_processor
    image_processor = create_image_processor()
    
    # Load base datasets
    from datasets import create_train_dataset, create_valid_dataset
    base_train = create_train_dataset()
    base_valid = create_valid_dataset()
    
    # Wrap datasets
    train_dataset = DETRDataset(base_train, image_processor)
    valid_dataset = DETRDataset(base_valid, image_processor)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )
    
    # Create model
    from models.deformable_detr import create_model
    model = create_model(num_classes=NUM_CLASSES)
    model = model.to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"{total_params:,} total parameters.\n")
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1)
    
    # Training
    save_dir = Path(OUT_DIR) / MODEL_NAME
    save_dir.mkdir(exist_ok=True, parents=True)
    
    loss_hist = Averager()
    
    for epoch in range(NUM_EPOCHS):
        model.train()
        loss_hist.reset()
        
        for i, batch in enumerate(train_loader):
            pixel_values = batch['pixel_values'].to(DEVICE)
            labels = [{k: v.to(DEVICE) for k, v in t.items()} for t in batch['labels']]
            
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            
            loss_hist.send(loss.item())
            
            if i % 50 == 0:
                print(f"Epoch [{epoch}][{i}/{len(train_loader)}] Loss: {loss.item():.4f}")
        
        scheduler.step()
        
        print(f"Epoch {epoch} - Avg Loss: {loss_hist.value:.4f}")
        
        if (epoch + 1) % 50 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, save_dir / f'model_epoch_{epoch}.pth')
    
    # Save final
    torch.save({
        'model_state_dict': model.state_dict(),
    }, save_dir / 'final_model.pth')
    
    print(f"\n✅ Training complete!")