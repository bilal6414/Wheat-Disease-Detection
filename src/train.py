import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json

from unet_model import UNet, combined_loss
from data_loader import get_data_loaders


class EarlyStopping:
    """Early stopping to prevent overfitting"""

    def __init__(self, patience=7, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


def dice_coefficient(pred, target, smooth=1.):
    """Calculate Dice coefficient for segmentation"""
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    intersection = (pred * target).sum(dim=[1, 2, 3])
    union = pred.sum(dim=[1, 2, 3]) + target.sum(dim=[1, 2, 3])

    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.mean()


def iou_score(pred, target, smooth=1.):
    """Calculate IoU (Intersection over Union) score"""
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    intersection = (pred * target).sum(dim=[1, 2, 3])
    union = pred.sum(dim=[1, 2, 3]) + target.sum(dim=[1, 2, 3]) - intersection

    iou = (intersection + smooth) / (union + smooth)
    return iou.mean()


def pixel_accuracy(pred, target):
    """Calculate pixel-wise accuracy"""
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    correct = (pred == target).float().sum()
    total = torch.numel(target)

    return correct / total


def calculate_metrics(pred, target):
    """Calculate comprehensive metrics"""
    pred = torch.sigmoid(pred)
    pred_binary = (pred > 0.5).float()

    # Flatten for sklearn metrics
    pred_flat = pred_binary.cpu().numpy().flatten()
    target_flat = target.cpu().numpy().flatten()

    # Calculate metrics
    accuracy = accuracy_score(target_flat, pred_flat)
    precision = precision_score(target_flat, pred_flat, zero_division=0)
    recall = recall_score(target_flat, pred_flat, zero_division=0)
    f1 = f1_score(target_flat, pred_flat, zero_division=0)

    # Dice and IoU (for disease class only - class 1)
    dice = dice_coefficient(pred[:, 1:2], target[:, 1:2])
    iou = iou_score(pred[:, 1:2], target[:, 1:2])

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'dice': dice.item(),
        'iou': iou.item()
    }


def train_epoch(model, train_loader, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    metrics_sum = {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1_score': 0, 'dice': 0, 'iou': 0}

    pbar = tqdm(train_loader, desc='Training')
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)
        loss = combined_loss(outputs, masks)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Calculate metrics
        metrics = calculate_metrics(outputs, masks)

        running_loss += loss.item()
        for key in metrics_sum:
            metrics_sum[key] += metrics[key]

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'dice': f'{metrics["dice"]:.4f}',
            'iou': f'{metrics["iou"]:.4f}'
        })

    # Average metrics
    num_batches = len(train_loader)
    avg_loss = running_loss / num_batches
    avg_metrics = {k: v / num_batches for k, v in metrics_sum.items()}

    return avg_loss, avg_metrics


def validate_epoch(model, val_loader, device):
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    metrics_sum = {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1_score': 0, 'dice': 0, 'iou': 0}

    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = combined_loss(outputs, masks)

            metrics = calculate_metrics(outputs, masks)

            running_loss += loss.item()
            for key in metrics_sum:
                metrics_sum[key] += metrics[key]

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'dice': f'{metrics["dice"]:.4f}',
                'iou': f'{metrics["iou"]:.4f}'
            })

    # Average metrics
    num_batches = len(val_loader)
    avg_loss = running_loss / num_batches
    avg_metrics = {k: v / num_batches for k, v in metrics_sum.items()}

    return avg_loss, avg_metrics


def save_checkpoint(model, optimizer, epoch, loss, metrics, filepath):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'metrics': metrics
    }
    torch.save(checkpoint, filepath)


def plot_training_history(train_losses, val_losses, train_metrics, val_metrics, save_path):
    """Plot training history"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    # Loss plot
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Val Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # Dice coefficient plot
    ax2.plot([m['dice'] for m in train_metrics], label='Train Dice')
    ax2.plot([m['dice'] for m in val_metrics], label='Val Dice')
    ax2.set_title('Dice Coefficient')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Dice')
    ax2.legend()
    ax2.grid(True)

    # IoU plot
    ax3.plot([m['iou'] for m in train_metrics], label='Train IoU')
    ax3.plot([m['iou'] for m in val_metrics], label='Val IoU')
    ax3.set_title('Intersection over Union (IoU)')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('IoU')
    ax3.legend()
    ax3.grid(True)

    # Accuracy plot
    ax4.plot([m['accuracy'] for m in train_metrics], label='Train Accuracy')
    ax4.plot([m['accuracy'] for m in val_metrics], label='Val Accuracy')
    ax4.set_title('Pixel Accuracy')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Accuracy')
    ax4.legend()
    ax4.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def train_model(config):
    """Main training function"""

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create data loaders
    data_loaders = get_data_loaders(
        config['data_dir'],
        batch_size=config['batch_size'],
        img_size=config['img_size']
    )

    # Create model
    model = UNet(n_channels=3, n_classes=2).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Optimizer and scheduler
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
    )

    # Early stopping
    early_stopping = EarlyStopping(patience=config['patience'])

    # Training history
    train_losses = []
    val_losses = []
    train_metrics_history = []
    val_metrics_history = []
    best_val_dice = 0.0

    print("Starting training...")
    start_time = time.time()

    for epoch in range(config['num_epochs']):
        epoch_start_time = time.time()

        # Train
        train_loss, train_metrics = train_epoch(model, data_loaders['train'], optimizer, device)

        # Validate
        val_loss, val_metrics = validate_epoch(model, data_loaders['val'], device)

        # Update learning rate
        scheduler.step(val_loss)

        # Store history
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_metrics_history.append(train_metrics)
        val_metrics_history.append(val_metrics)

        epoch_time = time.time() - epoch_start_time

        print(f"\nEpoch {epoch+1}/{config['num_epochs']} - {epoch_time:.1f}s")
        print(".4f")
        print(".4f")
        print(".4f")
        print(".4f")
        print(".4f")
        print(".4f")

        # Save best model
        if val_metrics['dice'] > best_val_dice:
            best_val_dice = val_metrics['dice']
            save_checkpoint(
                model, optimizer, epoch, val_loss, val_metrics,
                os.path.join(config['model_save_dir'], 'best_model.pth')
            )
            print("✓ Saved best model!")

        # Save latest model
        save_checkpoint(
            model, optimizer, epoch, val_loss, val_metrics,
            os.path.join(config['model_save_dir'], 'latest_model.pth')
        )

        # Early stopping
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print("Early stopping triggered!")
            break

    total_time = time.time() - start_time
    print(".1f")

    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_metrics': train_metrics_history,
        'val_metrics': val_metrics_history,
        'config': config,
        'total_time': total_time
    }

    with open(os.path.join(config['results_dir'], 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # Plot training history
    plot_training_history(
        train_losses, val_losses, train_metrics_history, val_metrics_history,
        os.path.join(config['results_dir'], 'training_history.png')
    )

    print("Training completed!")
    print(".4f")
    return model


if __name__ == "__main__":
    # Configuration
    config = {
        'data_dir': 'Dataset',
        'batch_size': 4,
        'img_size': 256,
        'learning_rate': 1e-4,
        'num_epochs': 50,
        'patience': 10,
        'model_save_dir': 'models',
        'results_dir': 'results'
    }

    # Create directories
    os.makedirs(config['model_save_dir'], exist_ok=True)
    os.makedirs(config['results_dir'], exist_ok=True)

    # Train model
    model = train_model(config)
