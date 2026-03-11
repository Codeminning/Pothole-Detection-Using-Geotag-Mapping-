# Pothole Detection Project (YOLOv8)

This project implements an end-to-end pothole detection system using **Python**, **YOLOv8**, and **OpenCV**. It includes modules for training a custom model and performing real-time detection via a webcam.

## Project Structure
```
pothole_detection_project/
│
├── dataset/             # Custom dataset in YOLO format
│   ├── images/          # Image files (.jpg, .png)
│   │   ├── train/
│   │   └── val/
│   ├── labels/          # YOLO label files (.txt)
│   │   ├── train/
│   │   └── val/
│   └── data.yaml        # Dataset configuration file
│
├── training/            # Training logic
│   ├── train_model.py
│   └── requirements.txt # Dependencies
│
├── detection/           # Inference logic
│   ├── webcam_detection.py
│   └── utils.py         # Helper functions
│
├── models/              # Saved model weights
│   └── pothole_model.pt
│
├── main.py              # Application entry point
└── README.md            # Documentation
```

## Setup & Installation

1. **Clone or create the project structure** as shown above.
2. **Install dependencies**:
   ```bash
   pip install -r training/requirements.txt
   ```

## Dataset Preparation
1. Place your training images in `dataset/images/train/` and validation images in `dataset/images/val/`.
2. Place corresponding YOLO format label files in `dataset/labels/train/` and `dataset/labels/val/`.
   - Each label file should have the format: `<class_id> <x_center> <y_center> <width> <height>` (normalized).
   - Class ID for 'pothole' is 0.

## How to Run

1. **Training**:
   - Run `python main.py` and select option **1**.
   - Ensure you have data in the `dataset/` directory.
   - The best model will be saved in the `runs/` directory. Copy the `best.pt` file to `models/pothole_model.pt`.

2. **Webcam Detection**:
   - Run `python main.py` and select option **2**.
   - If `models/pothole_model.pt` is missing, it will default to the base `yolov8n.pt` for demonstration.
   - Press **'q'** to exit the webcam view.

## Features
- **Real-time Processing**: Fast inference using YOLOv8.
- **Visual Feedback**: Bounding boxes and confidence scores are drawn only when potholes are detected.
- **Modular Design**: Separate modules for training, utilities, and detection.
