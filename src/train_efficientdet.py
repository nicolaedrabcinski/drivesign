"""
Train EfficientDet D2 - FIXED VERSION
"""
import torch
import torch.nn as nn
from pathlib import Path
import time
import numpy as np

from config import DEVICE, NUM_CLASSES, NUM_WORKERS, OUT_DIR
from datasets import create_train_dataset, create_valid_dataset
from custom_utils import Averager

try:
    from effdet import get_efficientdet_config, EfficientDet, DetBenchTrain
    from effdet.data import resolve_input_config
    EFFDET_AVAILABLE = True
except ImportError:
    EFFDET_AVAILABLE = False

# Configuration
NUM_EPOCHS = 200
BATCH_SIZE = 16  # EfficientDet can handle larger batches
IMG_SIZE = 512
MODEL_NAME = 'efficientdet_d2'

class EfficientDetDataset(torch.utils.data.Dataset):
    """Wrapper for EfficientDet format"""
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        img, target = self.base_dataset[idx]
        
        # EfficientDet expects:
        # - image: tensor [C, H, W]
        # - target: dict with 'bbox' (N, 4) and 'cls' (N,)
        
        boxes = target['boxes'].clone()
        labels = target['labels'].clone()
        
        # Convert to EfficientDet format
        return {
            'image': img,
            'target': {
                'bbox': boxes,
                'cls': labels,
            }
        }

def collate_fn(batch):
    """Custom collate for EfficientDet"""
    images = torch.stack([item['image'] for item in batch])
    targets = {
        'bbox': [item['target']['bbox'] for item in batch],
        'cls': [item['target']['cls'] for item in batch],
    }
    return images, targets

def train_epoch(model, loader, optimizer, device, epoch):
    """Train one epoch for EfficientDet"""
    model.train()
    loss_hist = Averager()
    
    for i, (images, targets) in enumerate(loader):
        images = images.to(device)
        
        # Move targets to device
        target_dict = {
            'bbox': [b.to(device) for b in targets['bbox']],
            'cls': [c.to(device) for c in targets['cls']],
        }
        
        optimizer.zero_grad()
        
        # Forward pass
        loss_dict = model(images, target_dict)
        
        # EfficientDet returns dict with losses
        if isinstance(loss_dict, dict):
            loss = sum(l for l in loss_dict.values() if l is not None)
        else:
            loss = loss_dict
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        
        optimizer.step()
        
        loss_hist.send(loss.item())
        
        if i % 10 == 0:
            print(f"Epoch [{epoch}][{i}/{len(loader)}] "
                  f"Loss: {loss.item():.4f} "
                  f"Avg Loss: {loss_hist.value:.4f}")
    
    return loss_hist.value

def save_checkpoint(save_dir, epoch, model, optimizer, name='model'):
    """Save model checkpoint"""
    # EfficientDet is wrapped in DetBenchTrain, save the inner model
    if hasattr(model, 'model'):
        model_state = model.model.state_dict()
    else:
        model_state = model.state_dict()
    
    torch.save({
        'epoch': epoch,
        'model_state_dict': model_state,
        'optimizer_state_dict': optimizer.state_dict(),
    }, f"{save_dir}/{name}.pth")

if __name__ == '__main__':
    if not EFFDET_AVAILABLE:
        print("❌ effdet not available. Installing...")
        import subprocess
        subprocess.run(["pip", "install", "effdet", "timm", "--break-system-packages"])
        print("✅ Installed! Please run the script again.")
        exit(0)
    
    print(f"\n{'='*80}")
    print(f"Training EfficientDet D2")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Image Size: {IMG_SIZE}x{IMG_SIZE}")
    print(f"{'='*80}\n")
    
    # Import model after checking availability
    from models.efficientdet_d2 import create_model
    
    # Load datasets
    base_train = create_train_dataset()
    base_valid = create_valid_dataset()
    
    train_dataset = EfficientDetDataset(base_train)
    valid_dataset = EfficientDetDataset(base_valid)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(valid_dataset)}")
    print(f"Batches per epoch: {len(train_loader)}\n")
    
    # Create model
    try:
        model = create_model(num_classes=NUM_CLASSES, image_size=IMG_SIZE)
        model = model.to(DEVICE)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{total_params:,} total parameters.")
        print(f"{trainable_params:,} training parameters.\n")
        
    except Exception as e:
        print(f"❌ Error creating model: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0001,
        weight_decay=0.0001
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        NUM_EPOCHS,
        eta_min=1e-6
    )
    
    # Training
    save_dir = Path(OUT_DIR) / MODEL_NAME
    save_dir.mkdir(exist_ok=True, parents=True)
    
    print(f"Starting training for {NUM_EPOCHS} epochs...")
    print(f"Models will be saved to: {save_dir}\n")
    
    best_loss = float('inf')
    train_losses = []
    
    for epoch in range(NUM_EPOCHS):
        # Train
        avg_loss = train_epoch(model, train_loader, optimizer, DEVICE, epoch)
        scheduler.step()
        
        train_losses.append(avg_loss)
        
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Avg Loss: {avg_loss:.4f}")
        print(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(str(save_dir), epoch, model, optimizer, name='best_model')
            print(f"  🏆 New best loss: {best_loss:.4f}")
        
        # Checkpoint every 50 epochs
        if (epoch + 1) % 50 == 0:
            save_checkpoint(str(save_dir), epoch, model, optimizer, name=f'checkpoint_epoch_{epoch}')
        
        print()
    
    # Save final
    save_checkpoint(str(save_dir), NUM_EPOCHS-1, model, optimizer, name='final_model')
    
    # Save loss plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses)
        plt.title('EfficientDet D2 Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.savefig(save_dir / 'train_loss.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Loss plot saved to: {save_dir / 'train_loss.png'}")
    except Exception as e:
        print(f"Could not save plot: {e}")
    
    # Final summary
    print(f"\n{'='*80}")
    print(f"TRAINING COMPLETE!")
    print(f"{'='*80}")
    print(f"Total epochs: {NUM_EPOCHS}")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Models saved to: {save_dir}")
    print(f"{'='*80}\n")
