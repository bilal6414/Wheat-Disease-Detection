# Wheat Disease Segmentation using U-Net

A deep learning project for semantic segmentation of wheat diseases using a lightweight U-Net architecture. This project is designed to work with small datasets and achieves high accuracy through data augmentation and optimized training.

## 🎯 Project Overview

This project implements a semantic segmentation model to identify diseased areas in wheat images. The model classifies pixels into two categories:
- **Background/Healthy**: Pixels belonging to healthy wheat plants
- **Disease**: Pixels showing signs of wheat diseases

## Installation & Setup

### Prerequisites

- Python 3.7+
- CUDA-compatible GPU (recommended for training)

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/bilal6414/Wheat-Disease-Detection.git
   cd Wheat-Disease-Detection
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**:
   ```bash
   python -c "import torch; print('PyTorch version:', torch.__version__)"
   ```

4. **Setup dataset**:
   ```bash
   # Create Dataset directory structure
   mkdir -p Dataset/train/images Dataset/train/masks Dataset/test/images Dataset/test/masks

   # Place your wheat disease images and masks in the appropriate directories
   # Images should be in JPG format, masks in PNG format
   # Each image should have a corresponding mask with the same filename
   ```

## 🏗️ Architecture

### U-Net Architecture

The project uses a lightweight U-Net architecture optimized for small datasets:

```
Input (256x256x3)
       ↓
   ┌─── Conv3x3 ── BatchNorm ── ReLU ── Dropout ── Conv3x3 ── BatchNorm ── ReLU ── Dropout ─┐
   │                                                                                       │
   ↓                                                                                       ↓
MaxPool2x2                                                                                UpConv2x2
   ↓                                                                                       ↑
   ┌─── Conv3x3 ── BatchNorm ── ReLU ── Dropout ── Conv3x3 ── BatchNorm ── ReLU ── Dropout ─┐
   │                                                                                       │
   ↓                                                                                       ↓
MaxPool2x2                                                                                UpConv2x2
   ↓                                                                                       ↑
   ┌─── Conv3x3 ── BatchNorm ── ReLU ── Dropout ── Conv3x3 ── BatchNorm ── ReLU ── Dropout ─┐
   │                                                                                       │
   ↓                                                                                       ↓
MaxPool2x2                                                                                UpConv2x2
   ↓                                                                                       ↑
   ┌─── Conv3x3 ── BatchNorm ── ReLU ── Dropout ── Conv3x3 ── BatchNorm ── ReLU ── Dropout ─┐
   │                                                                                       │
   ↓                                                                                       ↓
MaxPool2x2                                                                                UpConv2x2
   ↓                                                                                       ↑
   ┌─── Conv3x3 ── BatchNorm ── ReLU ── Dropout ── Conv3x3 ── BatchNorm ── ReLU ── Dropout ─┐
   │                                                                                       │
   ↓                                                                                       ↓
       Output (256x256x2)
```

### Key Features

- **Lightweight Design**: Reduced number of filters (32→64→128→256→512) compared to standard U-Net
- **Regularization**: Dropout layers (rate=0.1) to prevent overfitting on small datasets
- **Batch Normalization**: For stable training and faster convergence
- **Combined Loss**: BCE Loss + Dice Loss for better segmentation performance

### Model Specifications

- **Parameters**: ~7.8 million (optimized for small datasets)
- **Input Size**: 256×256×3
- **Output**: 256×256×2 (binary segmentation)
- **Activation**: ReLU for hidden layers, Sigmoid for output

## 📊 Dataset

The project uses a wheat disease dataset with the following structure:

```
Dataset/
├── train/
│   ├── images/     # ~90 training images
│   └── masks/      # Corresponding segmentation masks
└── test/
    ├── images/     # 10 test images
    └── masks/      # Corresponding segmentation masks
```

### Data Characteristics

- **Small Dataset**: ~100 training images
- **Binary Classification**: Healthy vs Diseased pixels
- **Image Format**: JPEG images with PNG masks
- **Resolution**: Variable (resized to 256×256 during training)

## 🚀 Installation & Setup

### Prerequisites

- Python 3.7+
- CUDA-compatible GPU (recommended for training)

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/bilal6414/Wheat-Disease-Detection.git
   cd Wheat-Disease-Detection
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**:
   ```bash
   python -c "import torch; print('PyTorch version:', torch.__version__)"
   ```

## 🏃‍♂️ Training

### Quick Start Training

Train the model with default settings:

```bash
python src/train.py
```

### Training Configuration

Key parameters in `src/train.py`:

```python
config = {
    'data_dir': 'Dataset',        # Path to dataset
    'batch_size': 4,              # Batch size (adjust based on GPU memory)
    'img_size': 256,              # Input image size
    'learning_rate': 1e-4,        # Initial learning rate
    'num_epochs': 50,             # Maximum training epochs
    'patience': 10,               # Early stopping patience
}
```

### Training Output

- **Model checkpoints**: Saved in `models/` directory
- **Training plots**: `results/training_history.png`
- **Training logs**: `results/training_history.json`

### Expected Performance

With proper training (50+ epochs), expect:
- **Dice Coefficient**: 70-85%
- **IoU Score**: 65-80%
- **Pixel Accuracy**: 85-95%

## 🔮 Inference

### Single Image Prediction

```bash
python src/inference.py --model_path models/best_model.pth --image_path path/to/image.jpg
```

### Batch Prediction

```bash
python src/inference.py --model_path models/best_model.pth --image_dir path/to/images/ --output_dir results/predictions/
```

### Inference Options

- `--threshold`: Prediction threshold (default: 0.5)
- `--device`: Device to run inference (auto/cpu/cuda)
- `--output_dir`: Directory to save results

### Output

For each image, the inference script generates:
- **Prediction mask**: Binary segmentation mask
- **Probability map**: Confidence scores for each pixel
- **Disease percentage**: Percentage of diseased pixels
- **Visualization**: Overlay of predictions on original image

## 📈 Results & Metrics

### Evaluation Metrics

The model is evaluated using multiple metrics:

- **Dice Coefficient**: Overlap between prediction and ground truth
- **IoU (Intersection over Union)**: Region-based accuracy metric
- **Pixel Accuracy**: Overall pixel-wise classification accuracy
- **Precision/Recall/F1-Score**: Classification metrics for disease class

### Sample Results

```
Epoch 50/50 - 45.2s
Train Loss: 0.2345, Dice: 0.8234, IoU: 0.7345
Val Loss: 0.3123, Dice: 0.7890, IoU: 0.6876
```

## 🛠️ Project Structure

```
Wheat-Disease-Detection/
├── src/
│   ├── unet_model.py      # U-Net architecture implementation
│   ├── data_loader.py     # Data loading and augmentation
│   ├── train.py          # Training script
│   └── inference.py      # Inference script
├── models/               # Saved model checkpoints
├── results/              # Training logs and visualizations
├── utils/                # Utility functions (if needed)
├── Dataset/              # Dataset directory
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## 🔧 Customization

### Modifying Architecture

To modify the U-Net architecture, edit `src/unet_model.py`:

```python
# Change number of filters
self.inc = DoubleConv(n_channels, 64)  # Increase base filters

# Add more layers
self.down5 = Down(512, 1024 // factor)
self.up5 = Up(1024, 512 // factor, bilinear=bilinear)
```

### Data Augmentation

Modify augmentation in `src/data_loader.py`:

```python
# Add more augmentations
A.ElasticDeformation(alpha=1, sigma=50, p=0.2),
A.GridDistortion(p=0.2),
```

### Training Parameters

Adjust training parameters in `src/train.py`:

```python
# Use different optimizer
optimizer = optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)

# Add learning rate scheduler
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
```

## 🐛 Troubleshooting

### Common Issues

1. **Out of Memory**: Reduce batch size in config
2. **Poor Performance**: Check data quality and increase augmentation
3. **Slow Training**: Ensure CUDA is available and GPU is being used

### GPU Memory Optimization

```python
# Enable memory optimization
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True
```

## 📝 License

This project is released under the MIT License. See LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📧 Contact

For questions or issues, please open a GitHub issue or contact the maintainers.

## 🔬 Future Improvements

- [ ] Implement ensemble methods
- [ ] Add attention mechanisms
- [ ] Support for multi-class segmentation
- [ ] Real-time inference optimization
- [ ] Cross-validation implementation

---

**Note**: This project is designed for research and educational purposes. For production use, additional validation and testing is recommended.
#   W h e a t - D i s e a s e - D e t e c t i o n 
 
 