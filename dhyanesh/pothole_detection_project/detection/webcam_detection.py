import cv2
import time
import os
import random
import geocoder
from ultralytics import YOLO
from .utils import draw_bounding_box, get_detection_metadata
from .logger import PotholeLogger

def load_model(model_path):
    """
    Loads the YOLOv8 model from the specified path.
    """
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Loading default yolov8n.pt")
        return YOLO('yolov8n.pt')
    return YOLO(model_path)

def detect_pothole(frame, model, confidence=0.5):
    """
    Runs inference on a single frame.
    """
    results = model.predict(frame, conf=confidence, verbose=False)
    return results[0].boxes

def get_simulated_gps():
    """
    Simulates GPS coordinates for the specified location in Tamil Nadu.
    """
    base_lat = 12.82470
    base_lon = 80.04525
    
    # Add small random variation to simulate movement
    lat = base_lat + random.uniform(-0.0001, 0.0001)
    lon = base_lon + random.uniform(-0.0001, 0.0001)
    return lat, lon

def start_webcam_detection(model_path):
    """
    Main loop for webcam detection with GPS logging.
    """
    model = load_model(model_path)
    logger = PotholeLogger()
    cap = cv2.VideoCapture(2) # Changed to 0 as it's the default primary camera
    
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        return

    print("Starting real-time detection with GPS logging. Press 'q' to exit.")
    
    last_log_time = 0
    log_cooldown = 5 # Log once every 5 seconds for same pothole cluster
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break
            
        detections = detect_pothole(frame, model)
        
        if len(detections) > 0:
            frame = draw_bounding_box(frame, detections)
            
            # Log detections if cooldown passed
            current_time = time.time()
            if current_time - last_log_time > log_cooldown:
                lat, lon = get_simulated_gps()
                # Log the most confident detection
                best_box = detections[0]
                metadata = get_detection_metadata(best_box)
                
                logger.log_detection(
                    lat=lat, 
                    lon=lon, 
                    conf=metadata["conf"], 
                    distance=metadata["distance"], 
                    severity=metadata["severity"]
                )
                last_log_time = current_time
        else:
            cv2.putText(frame, "Scanning for potholes...", (20, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Pothole Detection - YOLOv8", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Path to the trained model
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, '..', 'models', 'pothole_model.pt')
    start_webcam_detection(model_path)
