import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


class WheatDiseaseDataset(Dataset):
    """
    Dataset class for wheat disease segmentation

    Args:
        image_dir (str): Path to images directory
        mask_dir (str): Path to masks directory
        transform (albumentations.Compose): Data augmentation transforms
    """

    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform

        # Get all image files
        self.image_files = sorted([f for f in os.listdir(image_dir)
                                  if f.endswith(('.jpg', '.jpeg', '.png'))])

        print(f"Found {len(self.image_files)} images in {image_dir}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # Load image
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load mask
        mask_name = img_name.replace('.jpg', '.png')
        mask_path = os.path.join(self.mask_dir, mask_name)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Convert mask to binary (0 for background, 1 for disease)
        mask = (mask > 127).astype(np.uint8)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        # Convert to one-hot encoding for 2 classes (channels, height, width)
        mask_onehot = np.zeros((2, mask.shape[0], mask.shape[1]), dtype=np.float32)
        mask_onehot[0] = 1 - mask  # Background
        mask_onehot[1] = mask      # Disease

        return image, mask_onehot


def get_transforms(train=True, img_size=256):
    """
    Get data augmentation transforms

    Args:
        train (bool): Whether to apply training augmentations
        img_size (int): Target image size

    Returns:
        albumentations.Compose: Transform pipeline
    """

    if train:
        # Training transforms with augmentation
        transforms = A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(scale=(0.9, 1.1), translate_percent=(0.1, 0.1), rotate=(-15, 15), p=0.5),
            A.GaussianBlur(blur_limit=3, p=0.2),
            A.GaussNoise(var_limit=(10, 50), p=0.2),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ], is_check_shapes=False)
    else:
        # Validation/Test transforms (no augmentation)
        transforms = A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ], is_check_shapes=False)

    return transforms


def get_data_loaders(data_dir, batch_size=8, img_size=256, num_workers=0):
    """
    Create data loaders for training and validation

    Args:
        data_dir (str): Root data directory
        batch_size (int): Batch size
        img_size (int): Image size
        num_workers (int): Number of workers for data loading

    Returns:
        dict: Data loaders for train and val
    """

    # Paths
    train_img_dir = os.path.join(data_dir, 'train', 'images')
    train_mask_dir = os.path.join(data_dir, 'train', 'masks')
    val_img_dir = os.path.join(data_dir, 'test', 'images')  # Using test as validation
    val_mask_dir = os.path.join(data_dir, 'test', 'masks')

    # Transforms
    train_transforms = get_transforms(train=True, img_size=img_size)
    val_transforms = get_transforms(train=False, img_size=img_size)

    # Datasets
    train_dataset = WheatDiseaseDataset(train_img_dir, train_mask_dir, train_transforms)
    val_dataset = WheatDiseaseDataset(val_img_dir, val_mask_dir, val_transforms)

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return {
        'train': train_loader,
        'val': val_loader,
        'train_dataset': train_dataset,
        'val_dataset': val_dataset
    }


def calculate_class_weights(data_loader):
    """
    Calculate class weights for imbalanced datasets

    Args:
        data_loader: Data loader

    Returns:
        torch.Tensor: Class weights
    """
    total_pixels = 0
    class_counts = torch.zeros(2)

    for images, masks in data_loader:
        for mask in masks:
            class_counts += mask.sum(dim=[1, 2])
            total_pixels += mask.numel() / 2  # Divide by 2 classes

    # Calculate weights (inverse frequency)
    class_weights = total_pixels / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum()

    return class_weights


if __name__ == "__main__":
    # Test data loading
    data_loaders = get_data_loaders('Dataset', batch_size=2)

    print(f"Train dataset size: {len(data_loaders['train_dataset'])}")
    print(f"Val dataset size: {len(data_loaders['val_dataset'])}")

    # Test batch loading
    for images, masks in data_loaders['train']:
        print(f"Image batch shape: {images.shape}")
        print(f"Mask batch shape: {masks.shape}")
        break

    # Calculate class weights
    class_weights = calculate_class_weights(data_loaders['train'])
    print(f"Class weights: {class_weights}")
