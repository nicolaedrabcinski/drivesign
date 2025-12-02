"""
Train Faster RCNN ResNet101 - FIXED VERSION
"""
import torch
from pathlib import Path
from torch.utils.data import DataLoader

from torch_utils.engine import train_one_epoch, evaluate
from config import DEVICE, NUM_CLASSES, NUM_WORKERS, OUT_DIR
from datasets import create_train_dataset, create_valid_dataset
from models.fasterrcnn_resnet101 import create_model

# Configuration
NUM_EPOCHS = 200
BATCH_SIZE = 16  
MODEL_NAME = 'resnet101_fpn'

def save_model_checkpoint(save_dir, epoch, model, optimizer, name='model'):
    """Save model checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, f"{save_dir}/{name}.pth")

if __name__ == '__main__':
    print(f"\n{'='*80}")
    print(f"Training Faster RCNN ResNet101 FPN")
    print(f"{'='*80}\n")
    
    # Load datasets
    train_dataset = create_train_dataset()
    valid_dataset = create_valid_dataset()
    
    # Create data loaders with custom batch size
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=lambda x: tuple(zip(*x))
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=lambda x: tuple(zip(*x))
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(valid_dataset)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Batches per epoch: {len(train_loader)}\n")
    
    # Create model
    model = create_model(num_classes=NUM_CLASSES)
    model = model.to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{total_params:,} total parameters.")
    print(f"{trainable_params:,} training parameters.\n")
    
    # Optimizer and scheduler
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.0001, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=NUM_EPOCHS + 25, T_mult=1
    )
    
    # Training setup
    best_map = 0.0
    best_map_95 = 0.0
    train_loss_list = []
    
    save_dir = Path(OUT_DIR) / MODEL_NAME
    save_dir.mkdir(exist_ok=True, parents=True)
    
    print(f"Starting training for {NUM_EPOCHS} epochs...")
    print(f"Models will be saved to: {save_dir}\n")
    
    # Training loop
    for epoch in range(NUM_EPOCHS):
        # Train
        from custom_utils import Averager
        train_loss_hist = Averager()
        
        _, batch_loss_list = train_one_epoch(
            model, optimizer, train_loader, DEVICE, epoch,
            train_loss_hist, print_freq=20, scheduler=scheduler
        )
        
        train_loss_list.extend(batch_loss_list)
        
        # Validate
        coco_evaluator = evaluate(model, valid_loader, device=DEVICE)
        
        # Get mAP metrics
        coco_stats = coco_evaluator.coco_eval['bbox'].stats
        map_50 = coco_stats[1]      # AP @ IoU=0.50
        map_50_95 = coco_stats[0]   # AP @ IoU=0.50:0.95
        
        print(f"\nEpoch {epoch} Summary:")
        print(f"  mAP@0.5: {map_50:.4f}")
        print(f"  mAP@0.5:0.95: {map_50_95:.4f}")
        print(f"  Avg Loss: {train_loss_hist.value:.4f}")
        
        # Save best model
        if map_50 > best_map:
            best_map = map_50
            best_map_95 = map_50_95
            save_model_checkpoint(str(save_dir), epoch, model, optimizer, name='best_model')
            print(f"  🏆 New best mAP@0.5: {best_map:.4f}")
        
        # Save checkpoint every 50 epochs
        if (epoch + 1) % 50 == 0:
            save_model_checkpoint(str(save_dir), epoch, model, optimizer, name=f'checkpoint_epoch_{epoch}')
            print(f"  💾 Checkpoint saved at epoch {epoch}")
        
        print()
    
    # Save final model
    save_model_checkpoint(str(save_dir), NUM_EPOCHS-1, model, optimizer, name='final_model')
    
    # Save loss plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_loss_list)
        plt.title('Training Loss')
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.savefig(save_dir / 'train_loss.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Loss plot saved to: {save_dir / 'train_loss.png'}")
    except Exception as e:
        print(f"Could not save loss plot: {e}")
    
    # Final summary
    print(f"\n{'='*80}")
    print(f"TRAINING COMPLETE!")
    print(f"{'='*80}")
    print(f"Total epochs: {NUM_EPOCHS}")
    print(f"Best mAP@0.5: {best_map:.4f}")
    print(f"Best mAP@0.5:0.95: {best_map_95:.4f}")
    print(f"Models saved to: {save_dir}")
    print(f"{'='*80}\n")
