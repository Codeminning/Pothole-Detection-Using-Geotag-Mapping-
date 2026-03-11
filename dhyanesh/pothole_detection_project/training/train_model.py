from ultralytics import YOLO
import os

def train_model(data_path, epochs=50, imgsz=640, model_name='yolov8n.pt'):
    """
    Trains the YOLOv8 model on the specified dataset.
    """
    # Load a pretrained YOLOv8 model
    model = YOLO(model_name)

    # Train the model
    # data: path to the data.yaml file
    # epochs: number of training epochs
    # imgsz: input image size
    results = model.train(
        data=data_path,
        epochs=epochs,
        imgsz=imgsz,
        name='pothole_detection',
        exist_ok=True
    )
    
    # After training, copy the best model to the models directory
    best_model_path = os.path.join('runs', 'detect', 'pothole_detection', 'weights', 'best.pt')
    target_model_path = os.path.join(os.path.dirname(data_path), '..', 'models', 'pothole_model.pt')
    
    if os.path.exists(best_model_path):
        import shutil
        os.makedirs(os.path.dirname(target_model_path), exist_ok=True)
        shutil.copy(best_model_path, target_model_path)
        print(f"Training completed. Model saved to {target_model_path}")
    else:
        print("Training completed, but best.pt was not found.")
    
    # Export the model if needed
    # model.export(format='onnx')

if __name__ == "__main__":
    # Get the absolute path to data.yaml
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_yaml_path = os.path.join(current_dir, '..', 'dataset', 'data.yaml')
    
    train_model(data_yaml_path)
