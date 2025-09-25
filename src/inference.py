import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import cv2
import os
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2

from unet_model import UNet


class WheatDiseasePredictor:
    """
    Class for making predictions on wheat disease images
    """

    def __init__(self, model_path, device='auto'):
        """
        Initialize the predictor

        Args:
            model_path (str): Path to the trained model
            device (str): Device to run inference on ('auto', 'cpu', 'cuda')
        """
        self.device = self._get_device(device)
        self.model = self._load_model(model_path)
        self.transform = self._get_transform()

    def _get_device(self, device):
        """Get torch device"""
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(device)

    def _load_model(self, model_path):
        """Load trained model"""
        model = UNet(n_channels=3, n_classes=2)
        checkpoint = torch.load(model_path, map_location=self.device)

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.to(self.device)
        model.eval()
        print(f"Model loaded from {model_path}")
        return model

    def _get_transform(self):
        """Get preprocessing transform"""
        return A.Compose([
            A.Resize(256, 256),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

    def preprocess_image(self, image_path):
        """
        Preprocess image for model input

        Args:
            image_path (str): Path to input image

        Returns:
            torch.Tensor: Preprocessed image tensor
        """
        # Load image
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Apply transforms
        augmented = self.transform(image=image)
        image_tensor = augmented['image'].unsqueeze(0).to(self.device)

        return image_tensor, image.shape[:2]  # Return original size

    def predict(self, image_path, threshold=0.5):
        """
        Make prediction on a single image

        Args:
            image_path (str): Path to input image
            threshold (float): Threshold for binary classification

        Returns:
            dict: Prediction results
        """
        # Preprocess image
        image_tensor, original_size = self.preprocess_image(image_path)

        with torch.no_grad():
            # Forward pass
            output = self.model(image_tensor)

            # Apply sigmoid and threshold
            probabilities = torch.sigmoid(output)
            predictions = (probabilities > threshold).float()

        # Convert to numpy
        prob_disease = probabilities[0, 1].cpu().numpy()  # Disease class probability
        pred_mask = predictions[0, 1].cpu().numpy()      # Binary prediction mask

        # Resize prediction to original image size
        pred_mask_resized = cv2.resize(
            pred_mask.astype(np.uint8),
            (original_size[1], original_size[0]),  # (width, height)
            interpolation=cv2.INTER_NEAREST
        )

        prob_mask_resized = cv2.resize(
            prob_disease,
            (original_size[1], original_size[0]),
            interpolation=cv2.INTER_LINEAR
        )

        # Calculate disease percentage
        disease_pixels = np.sum(pred_mask_resized)
        total_pixels = pred_mask_resized.size
        disease_percentage = (disease_pixels / total_pixels) * 100

        return {
            'prediction_mask': pred_mask_resized,
            'probability_mask': prob_mask_resized,
            'disease_percentage': disease_percentage,
            'has_disease': disease_percentage > 1.0,  # Threshold for disease detection
            'original_size': original_size
        }

    def visualize_prediction(self, image_path, prediction_results, save_path=None):
        """
        Visualize prediction results

        Args:
            image_path (str): Path to original image
            prediction_results (dict): Results from predict()
            save_path (str): Path to save visualization (optional)
        """
        # Load original image
        original_image = cv2.imread(image_path)
        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

        # Create overlay
        mask = prediction_results['prediction_mask']
        prob_mask = prediction_results['probability_mask']

        # Create colored overlay (red for disease)
        overlay = np.zeros_like(original_image)
        overlay[mask == 1] = [255, 0, 0]  # Red for disease areas

        # Blend original image with overlay
        alpha = 0.5
        blended = cv2.addWeighted(original_image, 1, overlay, alpha, 0)

        # Create figure with subplots
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # Original image
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        # Prediction mask
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title('Disease Mask')
        axes[1].axis('off')

        # Probability heatmap
        im = axes[2].imshow(prob_mask, cmap='hot', vmin=0, vmax=1)
        axes[2].set_title('Disease Probability')
        axes[2].axis('off')
        plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

        # Overlay
        axes[3].imshow(blended)
        axes[3].set_title(f"Disease Overlay\n{prediction_results['disease_percentage']:.1f}% Disease")
        axes[3].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        else:
            plt.show()

        plt.close()

    def predict_batch(self, image_paths, threshold=0.5, output_dir=None):
        """
        Make predictions on multiple images

        Args:
            image_paths (list): List of image paths
            threshold (float): Prediction threshold
            output_dir (str): Directory to save results (optional)

        Returns:
            list: List of prediction results
        """
        results = []

        for image_path in image_paths:
            print(f"Processing {image_path}...")

            try:
                # Make prediction
                prediction = self.predict(image_path, threshold)

                # Add image path to results
                prediction['image_path'] = image_path
                results.append(prediction)

                # Save visualization if output directory provided
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                    base_name = Path(image_path).stem
                    vis_path = os.path.join(output_dir, f"{base_name}_prediction.png")
                    self.visualize_prediction(image_path, prediction, vis_path)

                    # Save prediction mask
                    mask_path = os.path.join(output_dir, f"{base_name}_mask.png")
                    cv2.imwrite(mask_path, (prediction['prediction_mask'] * 255).astype(np.uint8))

            except Exception as e:
                print(f"Error processing {image_path}: {str(e)}")
                continue

        return results

    def save_results_csv(self, results, output_path):
        """
        Save prediction results to CSV

        Args:
            results (list): List of prediction results
            output_path (str): Path to save CSV
        """
        import pandas as pd

        df_data = []
        for result in results:
            df_data.append({
                'image_path': result['image_path'],
                'disease_percentage': result['disease_percentage'],
                'has_disease': result['has_disease'],
                'original_width': result['original_size'][1],
                'original_height': result['original_size'][0]
            })

        df = pd.DataFrame(df_data)
        df.to_csv(output_path, index=False)
        print(f"Results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Wheat Disease Segmentation Inference')
    parser.add_argument('--model_path', type=str, default='models/best_model.pth',
                        help='Path to trained model')
    parser.add_argument('--image_path', type=str, help='Path to single image')
    parser.add_argument('--image_dir', type=str, help='Path to directory of images')
    parser.add_argument('--output_dir', type=str, default='results/predictions',
                        help='Output directory for results')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Prediction threshold')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to run inference (auto, cpu, cuda)')

    args = parser.parse_args()

    # Initialize predictor
    predictor = WheatDiseasePredictor(args.model_path, args.device)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    if args.image_path:
        # Single image prediction
        print(f"Making prediction on {args.image_path}")

        prediction = predictor.predict(args.image_path, args.threshold)

        print(".1f")
        print(f"Has disease: {prediction['has_disease']}")

        # Visualize and save
        vis_path = os.path.join(args.output_dir, f"{Path(args.image_path).stem}_prediction.png")
        predictor.visualize_prediction(args.image_path, prediction, vis_path)

    elif args.image_dir:
        # Batch prediction
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_paths = []

        for ext in image_extensions:
            image_paths.extend(list(Path(args.image_dir).glob(f'**/*{ext}')))
            image_paths.extend(list(Path(args.image_dir).glob(f'**/*{ext.upper()}')))

        if not image_paths:
            print(f"No images found in {args.image_dir}")
            return

        print(f"Found {len(image_paths)} images for prediction")

        # Make predictions
        results = predictor.predict_batch(image_paths, args.threshold, args.output_dir)

        # Save results to CSV
        csv_path = os.path.join(args.output_dir, 'predictions.csv')
        predictor.save_results_csv(results, csv_path)

        # Print summary
        disease_count = sum(1 for r in results if r['has_disease'])
        avg_disease_pct = np.mean([r['disease_percentage'] for r in results])

        print(f"\nSummary:")
        print(f"Total images processed: {len(results)}")
        print(f"Images with disease: {disease_count}")
        print(".1f")

    else:
        print("Please provide either --image_path or --image_dir")


if __name__ == "__main__":
    main()
