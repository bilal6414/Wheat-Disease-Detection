#!/usr/bin/env python3
"""
Quick training script for 1 epoch to test the setup.
Run this to verify training works before full training.
"""

import torch
import sys
import os

# Add src to path
sys.path.append('src')

try:
    from unet_model import UNet, combined_loss
    from data_loader import get_data_loaders
    print("✅ Imports successful")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Please install dependencies: pip install -r requirements.txt")
    sys.exit(1)

def test_training():
    """Test training for 1 epoch"""
    print("🚀 Testing training for 1 epoch...")

    # Check CUDA availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    try:
        data_loaders = get_data_loaders('Dataset', batch_size=2, img_size=256)
        print("✅ Data loading successful")
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return False

    # Create model
    model = UNet(n_channels=3, n_classes=2).to(device)
    print(f"✅ Model created with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters")

    # Test forward pass
    try:
        images, masks = next(iter(data_loaders['train']))
        images = images.to(device)
        masks = masks.to(device)

        with torch.no_grad():
            outputs = model(images)
            loss = combined_loss(outputs, masks)

        print("✅ Forward pass successful")
        print(f"   Forward pass loss: {loss.item():.4f}")
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        return False

    # Test training step
    try:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        optimizer.zero_grad()
        outputs = model(images)
        loss = combined_loss(outputs, masks)
        loss.backward()
        optimizer.step()

        print("✅ Training step successful")
        print(f"   Training step loss: {loss.item():.4f}")
    except Exception as e:
        print(f"❌ Training step failed: {e}")
        return False

    print("🎉 Training test completed successfully!")
    print("\nYou can now run full training with:")
    print("python src/train.py")
    return True

if __name__ == "__main__":
    success = test_training()
    sys.exit(0 if success else 1)
