import os
import sys

# Add project root to sys.path to allow imports from subdirectories
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from training.train_model import train_model
from detection.webcam_detection import start_webcam_detection

def main():
    """
    Main entry point for the Pothole Detection Project.
    """
    print("=========================================")
    print("   Pothole Detection Project (YOLOv8)   ")
    print("=========================================")
    print("1. Train Model")
    print("2. Start Real-time Webcam Detection")
    print("3. Exit")
    
    choice = input("\nEnter your choice (1/2/3): ")
    
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_yaml = os.path.join(base_dir, 'dataset', 'data.yaml')
    model_path = os.path.join(base_dir, 'models', 'pothole_model.pt')
    
    if choice == '1':
        print("\nStarting Training Mode...")
        # Check if dataset exists
        train_img_dir = os.path.join(base_dir, 'dataset', 'images', 'train')
        if not os.path.exists(train_img_dir) or not os.listdir(train_img_dir):
            print(f"Error: Training dataset not found in {train_img_dir}")
            print("Please add pothole images to the dataset/images/train directory.")
            return
            
        train_model(data_yaml)
        
    elif choice == '2':
        print("\nStarting Webcam Detection Mode...")
        start_webcam_detection(model_path)
        
    elif choice == '3':
        print("Exiting...")
        sys.exit()
    else:
        print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
