"""
Quick test EfficientDet - 10 epochs
"""
import torch
from pathlib import Path

try:
    from effdet import get_efficientdet_config
    EFFDET_AVAILABLE = True
except ImportError:
    EFFDET_AVAILABLE = False

from config import DEVICE, NUM_CLASSES, NUM_WORKERS, OUT_DIR
from datasets import create_train_dataset, create_valid_dataset
from custom_utils import Averager

NUM_EPOCHS = 10
BATCH_SIZE = 16
IMG_SIZE = 512
MODEL_NAME = 'efficientdet_d2_test'

class EfficientDetDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        img, target = self.base_dataset[idx]
        return {
            'image': img,
            'target': {
                'bbox': target['boxes'].clone(),
                'cls': target['labels'].clone(),
            }
        }

def collate_fn(batch):
    images = torch.stack([item['image'] for item in batch])
    targets = {
        'bbox': [item['target']['bbox'] for item in batch],
        'cls': [item['target']['cls'] for item in batch],
    }
    return images, targets

if __name__ == '__main__':
    if not EFFDET_AVAILABLE:
        print("❌ effdet not available. Run: pip install effdet timm")
        exit(1)
    
    print("\n=== Quick Test EfficientDet D2 (10 epochs) ===\n")
    
    from models.efficientdet_d2 import create_model
    
    # Datasets
    train_dataset = EfficientDetDataset(create_train_dataset())
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, collate_fn=collate_fn, pin_memory=True
    )
    
    print(f"Training: {len(train_dataset)} samples")
    print(f"Batch size: {BATCH_SIZE}\n")
    
    # Model
    model = create_model(num_classes=NUM_CLASSES, image_size=IMG_SIZE).to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"{total_params:,} total parameters.\n")
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
    
    # Training
    save_dir = Path(OUT_DIR) / MODEL_NAME
    save_dir.mkdir(exist_ok=True, parents=True)
    
    best_loss = float('inf')
    
    for epoch in range(NUM_EPOCHS):
        model.train()
        loss_hist = Averager()
        
        for i, (images, targets) in enumerate(train_loader):
            images = images.to(DEVICE)
            target_dict = {
                'bbox': [b.to(DEVICE) for b in targets['bbox']],
                'cls': [c.to(DEVICE) for c in targets['cls']],
            }
            
            optimizer.zero_grad()
            loss_dict = model(images, target_dict)
            loss = sum(l for l in loss_dict.values() if l is not None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            
            loss_hist.send(loss.item())
            
            if i % 5 == 0:
                print(f"[{epoch}][{i}/{len(train_loader)}] Loss: {loss.item():.4f}")
        
        avg_loss = loss_hist.value
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            print(f"🏆 Epoch {epoch} - New best loss: {best_loss:.4f}\n")
        else:
            print(f"Epoch {epoch} - Loss: {avg_loss:.4f}\n")
    
    print(f"\n✅ Test complete! Best loss: {best_loss:.4f}\n")
