"""
Pothole Detection Model Training Script
Dataset: Pothole Detection Dataset from Kaggle
https://www.kaggle.com/datasets/atulyakumar98/pothole-detection-dataset
"""

import os
import sys
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import random
from pathlib import Path

# Deep Learning Libraries
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from torchvision.ops import nms

# Metrics and utilities
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import albumentations as A
from albumentations.pytorch import ToTensorV2
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# Configuration
class Config:
    # Paths - Update these according to your dataset location
    DATA_DIR = r"C:\Users\souro\OneDrive\Desktop\pothole\archive"
    IMAGES_DIR = os.path.join(DATA_DIR, "Pothole Detection.v2-raw.voc", "train")
    ANNOTATIONS_DIR = os.path.join(DATA_DIR, "Pothole Detection.v2-raw.voc", "train")
    
    # Model parameters
    MODEL_NAME = "fasterrcnn_resnet50_fpn"
    NUM_CLASSES = 2  # background + pothole
    BATCH_SIZE = 8
    NUM_EPOCHS = 20
    LEARNING_RATE = 0.001
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Image parameters
    IMG_SIZE = 640
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    
    # Save paths
    SAVE_DIR = "./saved_models"
    LOG_DIR = "./logs"
    
    def __init__(self):
        os.makedirs(self.SAVE_DIR, exist_ok=True)
        os.makedirs(self.LOG_DIR, exist_ok=True)

config = Config()

# Data Preparation
class PotholeDataset(Dataset):
    def __init__(self, image_dir, annotation_dir, transform=None, img_size=640):
        self.image_dir = image_dir
        self.annotation_dir = annotation_dir
        self.transform = transform
        self.img_size = img_size
        
        # Get all image files
        self.image_files = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        # Parse annotations
        self.annotations = self._parse_annotations()
        
    def _parse_annotations(self):
        annotations = {}
        
        for img_file in tqdm(self.image_files, desc="Parsing annotations"):
            annotation_file = os.path.splitext(img_file)[0] + '.xml'
            annotation_path = os.path.join(self.annotation_dir, annotation_file)
            
            if os.path.exists(annotation_path):
                boxes, labels = self._parse_voc_xml(annotation_path)
                annotations[img_file] = {
                    'boxes': boxes,
                    'labels': labels
                }
            else:
                annotations[img_file] = {
                    'boxes': [],
                    'labels': []
                }
        
        return annotations
    
    def _parse_voc_xml(self, xml_path):
        import xml.etree.ElementTree as ET
        
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        boxes = []
        labels = []
        
        img_width = int(root.find('size/width').text)
        img_height = int(root.find('size/height').text)
        
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            if class_name.lower() == 'pothole':
                bbox = obj.find('bndbox')
                xmin = int(bbox.find('xmin').text)
                ymin = int(bbox.find('ymin').text)
                xmax = int(bbox.find('xmax').text)
                ymax = int(bbox.find('ymax').text)
                
                # Normalize coordinates
                xmin_norm = xmin / img_width
                ymin_norm = ymin / img_height
                xmax_norm = xmax / img_width
                ymax_norm = ymax / img_height
                
                boxes.append([xmin_norm, ymin_norm, xmax_norm, ymax_norm])
                labels.append(1)  # 1 for pothole
        
        return boxes, labels
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        # Read image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_h, original_w = image.shape[:2]
        
        # Resize image
        image = cv2.resize(image, (self.img_size, self.img_size))
        
        # Get annotations
        annotation = self.annotations[img_name]
        boxes = annotation['boxes']
        labels = annotation['labels']
        
        # Convert normalized boxes to resized image coordinates
        boxes_resized = []
        for box in boxes:
            xmin, ymin, xmax, ymax = box
            xmin = int(xmin * original_w * (self.img_size / original_w))
            ymin = int(ymin * original_h * (self.img_size / original_h))
            xmax = int(xmax * original_w * (self.img_size / original_w))
            ymax = int(ymax * original_h * (self.img_size / original_h))
            boxes_resized.append([xmin, ymin, xmax, ymax])
        
        # Convert to tensors
        boxes = torch.as_tensor(boxes_resized, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        
        # Target dictionary
        target = {
            'boxes': boxes,
            'labels': labels,
            'area': area,
            'image_id': torch.tensor([idx]),
            'iscrowd': torch.zeros((len(labels),), dtype=torch.int64)
        }
        
        # Apply transformations
        if self.transform:
            transformed = self.transform(image=image, bboxes=boxes_resized, labels=labels)
            image = transformed['image']
            # Note: For object detection, we need to handle transformations carefully
        
        # Convert image to tensor and normalize
        image = transforms.ToTensor()(image)
        image = transforms.Normalize(mean=config.MEAN, std=config.STD)(image)
        
        return image, target

# Data augmentation
def get_transform(train=True):
    if train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.RandomGamma(p=0.2),
            A.Blur(blur_limit=3, p=0.1),
            A.MedianBlur(blur_limit=3, p=0.1),
            A.ToGray(p=0.1),
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))
    else:
        return A.Compose([], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))

# Model Definition
class PotholeDetector(nn.Module):
    def __init__(self, num_classes=config.NUM_CLASSES, model_name=config.MODEL_NAME):
        super(PotholeDetector, self).__init__()
        
        if model_name == "fasterrcnn_resnet50_fpn":
            self.model = models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
            # Replace the classifier with new one for pothole detection
            in_features = self.model.roi_heads.box_predictor.cls_score.in_features
            self.model.roi_heads.box_predictor = models.detection.faster_rcnn.FastRCNNPredictor(
                in_features, num_classes
            )
        elif model_name == "retinanet_resnet50_fpn":
            self.model = models.detection.retinanet_resnet50_fpn(pretrained=True)
            in_features = self.model.head.classification_head.conv[0].in_channels
            num_anchors = self.model.head.classification_head.num_anchors
            self.model.head.classification_head.num_classes = num_classes
            cls_logits = nn.Conv2d(in_features, num_anchors * num_classes, kernel_size=3, stride=1, padding=1)
            nn.init.normal_(cls_logits.weight, std=0.01)
            nn.init.constant_(cls_logits.bias, -np.log((1 - 0.01) / 0.01))
            self.model.head.classification_head.cls_logits = cls_logits
        else:
            raise ValueError(f"Model {model_name} not supported")
    
    def forward(self, images, targets=None):
        return self.model(images, targets)

# Training Function
def train_epoch(model, dataloader, optimizer, device, epoch):
    model.train()
    total_loss = 0
    loss_dict_history = {
        'loss_classifier': [],
        'loss_box_reg': [],
        'loss_objectness': [],
        'loss_rpn_box_reg': []
    }
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1} Training")
    for batch_idx, (images, targets) in enumerate(pbar):
        images = [image.to(device) for image in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Forward pass
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        
        # Backward pass
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()
        
        # Update metrics
        total_loss += losses.item()
        for k, v in loss_dict.items():
            loss_dict_history[k].append(v.item())
        
        # Update progress bar
        pbar.set_postfix({
            'loss': losses.item(),
            'avg_loss': total_loss / (batch_idx + 1)
        })
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss, loss_dict_history

# Validation Function
def validate_epoch(model, dataloader, device, epoch):
    model.eval()
    total_loss = 0
    predictions = []
    ground_truths = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1} Validation")
        for batch_idx, (images, targets) in enumerate(pbar):
            images = [image.to(device) for image in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            # Forward pass
            with torch.no_grad():
                outputs = model(images)
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
            
            total_loss += losses.item()
            
            # Store predictions for evaluation
            for i, output in enumerate(outputs):
                pred_boxes = output['boxes'].cpu().numpy()
                pred_scores = output['scores'].cpu().numpy()
                pred_labels = output['labels'].cpu().numpy()
                
                # Apply Non-Maximum Suppression
                keep_indices = nms(
                    torch.tensor(pred_boxes),
                    torch.tensor(pred_scores),
                    iou_threshold=0.5
                )
                
                predictions.append({
                    'boxes': pred_boxes[keep_indices],
                    'scores': pred_scores[keep_indices],
                    'labels': pred_labels[keep_indices]
                })
                
                # Store ground truth
                gt_boxes = targets[i]['boxes'].cpu().numpy()
                gt_labels = targets[i]['labels'].cpu().numpy()
                ground_truths.append({
                    'boxes': gt_boxes,
                    'labels': gt_labels
                })
            
            pbar.set_postfix({
                'val_loss': losses.item(),
                'avg_val_loss': total_loss / (batch_idx + 1)
            })
    
    avg_val_loss = total_loss / len(dataloader)
    return avg_val_loss, predictions, ground_truths

# Calculate mAP (Mean Average Precision)
def calculate_map(predictions, ground_truths, iou_threshold=0.5):
    """Calculate mean Average Precision"""
    aps = []
    
    for pred, gt in zip(predictions, ground_truths):
        if len(pred['boxes']) == 0 or len(gt['boxes']) == 0:
            continue
        
        # Calculate IoU between predictions and ground truth
        ious = []
        for pred_box in pred['boxes']:
            for gt_box in gt['boxes']:
                iou = calculate_iou(pred_box, gt_box)
                ious.append(iou)
        
        # Calculate precision and recall
        if len(ious) > 0:
            ious = np.array(ious)
            matches = ious > iou_threshold
            true_positives = np.sum(matches)
            false_positives = len(pred['boxes']) - true_positives
            false_negatives = len(gt['boxes']) - true_positives
            
            precision = true_positives / (true_positives + false_positives + 1e-6)
            recall = true_positives / (true_positives + false_negatives + 1e-6)
            
            # Calculate AP
            ap = precision * recall
            aps.append(ap)
    
    return np.mean(aps) if len(aps) > 0 else 0.0

def calculate_iou(box1, box2):
    """Calculate Intersection over Union"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / (union + 1e-6)

# Visualization Functions
def plot_training_history(train_losses, val_losses, save_path):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def visualize_predictions(image, predictions, ground_truth=None, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Convert tensor to numpy for visualization
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy().transpose(1, 2, 0)
        image = image * np.array(config.STD) + np.array(config.MEAN)
        image = np.clip(image, 0, 1)
    
    # Plot image with predictions
    ax1 = axes[0]
    ax1.imshow(image)
    ax1.set_title('Predictions')
    
    for box, score, label in zip(predictions['boxes'], predictions['scores'], predictions['labels']):
        if score > 0.5:  # Confidence threshold
            x1, y1, x2, y2 = box
            rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2, edgecolor='r', facecolor='none')
            ax1.add_patch(rect)
            ax1.text(x1, y1-5, f'Pothole: {score:.2f}', color='r', fontsize=8, 
                    bbox=dict(facecolor='white', alpha=0.7))
    
    # Plot image with ground truth
    if ground_truth is not None:
        ax2 = axes[1]
        ax2.imshow(image)
        ax2.set_title('Ground Truth')
        
        for box, label in zip(ground_truth['boxes'], ground_truth['labels']):
            x1, y1, x2, y2 = box
            rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2, edgecolor='g', facecolor='none')
            ax2.add_patch(rect)
            ax2.text(x1, y1-5, 'Pothole', color='g', fontsize=8, 
                    bbox=dict(facecolor='white', alpha=0.7))
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

# Main Training Pipeline
def main():
    print("=" * 50)
    print("Pothole Detection Model Training")
    print(f"Device: {config.DEVICE}")
    print(f"Model: {config.MODEL_NAME}")
    print("=" * 50)
    
    # Load dataset
    print("\n1. Loading dataset...")
    full_dataset = PotholeDataset(
        image_dir=config.IMAGES_DIR,
        annotation_dir=config.ANNOTATIONS_DIR,
        img_size=config.IMG_SIZE
    )
    
    # Split dataset
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    print(f"Total samples: {len(full_dataset)}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create data loaders
    def collate_fn(batch):
        return tuple(zip(*batch))
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # Initialize model
    print("\n2. Initializing model...")
    model = PotholeDetector(num_classes=config.NUM_CLASSES)
    model = model.to(config.DEVICE)
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)
    
    # Training loop
    print("\n3. Starting training...")
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    mAP_scores = []
    
    for epoch in range(config.NUM_EPOCHS):
        print(f"\n{'='*30} Epoch {epoch+1}/{config.NUM_EPOCHS} {'='*30}")
        
        # Training
        train_loss, train_loss_dict = train_epoch(model, train_loader, optimizer, config.DEVICE, epoch)
        train_losses.append(train_loss)
        
        # Validation
        val_loss, predictions, ground_truths = validate_epoch(model, val_loader, config.DEVICE, epoch)
        val_losses.append(val_loss)
        
        # Calculate mAP
        mAP = calculate_map(predictions, ground_truths)
        mAP_scores.append(mAP)
        
        # Update scheduler
        scheduler.step()
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"mAP: {mAP:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'mAP': mAP,
            }, os.path.join(config.SAVE_DIR, 'best_model.pth'))
            print(f"Best model saved at epoch {epoch+1}")
        
        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'mAP': mAP,
            }, os.path.join(config.SAVE_DIR, f'checkpoint_epoch_{epoch+1}.pth'))
    
    # Save final model
    torch.save({
        'epoch': config.NUM_EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, os.path.join(config.SAVE_DIR, 'final_model.pth'))
    
    # Plot training history
    print("\n4. Plotting training history...")
    plot_training_history(train_losses, val_losses, os.path.join(config.LOG_DIR, 'training_history.png'))
    
    # Visualize predictions on validation samples
    print("\n5. Visualizing predictions...")
    model.eval()
    val_samples = random.sample(list(val_dataset), min(3, len(val_dataset)))
    
    for i, (image, target) in enumerate(val_samples):
        image_tensor = image.unsqueeze(0).to(config.DEVICE)
        
        with torch.no_grad():
            prediction = model(image_tensor)[0]
        
        # Convert prediction to CPU
        prediction = {k: v.cpu() for k, v in prediction.items()}
        
        # Visualize
        visualize_predictions(
            image,
            prediction,
            target,
            save_path=os.path.join(config.LOG_DIR, f'prediction_sample_{i+1}.png')
        )
    
    # Print final metrics
    print("\n" + "="*50)
    print("Training Complete!")
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print(f"Best mAP: {max(mAP_scores):.4f}")
    print(f"Final mAP: {mAP_scores[-1]:.4f}")
    print(f"Models saved in: {config.SAVE_DIR}")
    print("="*50)

# Inference Function
def predict_potholes(model, image_path, confidence_threshold=0.5):
    """
    Perform inference on a single image
    """
    # Load and preprocess image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_h, original_w = image_rgb.shape[:2]
    
    # Resize and normalize
    image_resized = cv2.resize(image_rgb, (config.IMG_SIZE, config.IMG_SIZE))
    image_tensor = transforms.ToTensor()(image_resized)
    image_tensor = transforms.Normalize(mean=config.MEAN, std=config.STD)(image_tensor)
    image_tensor = image_tensor.unsqueeze(0).to(config.DEVICE)
    
    # Inference
    model.eval()
    with torch.no_grad():
        predictions = model(image_tensor)[0]
    
    # Process predictions
    boxes = predictions['boxes'].cpu().numpy()
    scores = predictions['scores'].cpu().numpy()
    labels = predictions['labels'].cpu().numpy()
    
    # Filter by confidence
    mask = scores >= confidence_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    labels = labels[mask]
    
    # Convert boxes to original image size
    boxes[:, 0] = boxes[:, 0] * original_w / config.IMG_SIZE
    boxes[:, 1] = boxes[:, 1] * original_h / config.IMG_SIZE
    boxes[:, 2] = boxes[:, 2] * original_w / config.IMG_SIZE
    boxes[:, 3] = boxes[:, 3] * original_h / config.IMG_SIZE
    
    return {
        'boxes': boxes,
        'scores': scores,
        'labels': labels,
        'original_image': image,
        'processed_image': image_resized
    }

if __name__ == "__main__":
    # Check if dataset exists
    if not os.path.exists(config.IMAGES_DIR):
        print(f"Error: Dataset not found at {config.IMAGES_DIR}")
        print("Please download the dataset from:")
        print("https://www.kaggle.com/datasets/atulyakumar98/pothole-detection-dataset")
        print("\nAnd update the DATA_DIR in Config class")
        sys.exit(1)
    
    # Run training
    main()
    
    # Example usage of prediction function
    print("\n\nExample Inference:")
    
    # Load trained model for inference
    model = PotholeDetector(num_classes=config.NUM_CLASSES)
    checkpoint = torch.load(os.path.join(config.SAVE_DIR, 'best_model.pth'), 
                          map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(config.DEVICE)
    model.eval()
    
    # Find a test image
    test_images = [f for f in os.listdir(config.IMAGES_DIR) 
                  if f.endswith(('.jpg', '.jpeg', '.png'))]
    if test_images:
        test_image_path = os.path.join(config.IMAGES_DIR, test_images[0])
        print(f"Testing on: {test_images[0]}")
        
        # Perform prediction
        results = predict_potholes(model, test_image_path, confidence_threshold=0.5)
        
        print(f"\nDetected {len(results['boxes'])} pothole(s)")
        for i, (box, score) in enumerate(zip(results['boxes'], results['scores'])):
            print(f"Pothole {i+1}:")
            print(f"  Bounding Box: {box.astype(int)}")
            print(f"  Confidence: {score:.4f}")