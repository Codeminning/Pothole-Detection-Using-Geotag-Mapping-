import cv2

# Distance Estimation Constants
# KNOWN_WIDTH is the average width of a pothole in meters (approx 0.5m)
KNOWN_WIDTH = 0.5
# FOCAL_LENGTH is a pre-calibrated value for the camera. 
# For a standard webcam at 640x480, it's roughly 600-700.
FOCAL_LENGTH = 600

def estimate_distance(pixel_width):
    """
    Estimates the distance to the pothole based on its width in pixels.
    Formula: Distance = (Known Width * Focal Length) / Pixel Width
    """
    if pixel_width == 0:
        return 0
    return (KNOWN_WIDTH * FOCAL_LENGTH) / pixel_width

def get_detection_metadata(box):
    """
    Calculates distance and severity for a single detection box.
    """
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    pixel_width = x2 - x1
    distance = estimate_distance(pixel_width)
    
    if distance < 2.0:
        severity = "CRITICAL"
        color = (0, 0, 255) # Red
    elif distance < 5.0:
        severity = "WARNING"
        color = (0, 165, 255) # Orange
    else:
        severity = "CAUTION"
        color = (0, 255, 255) # Yellow
        
    return {
        "coords": (x1, y1, x2, y2),
        "distance": round(distance, 2),
        "severity": severity,
        "color": color,
        "conf": float(box.conf[0])
    }

def draw_bounding_box(frame, detections):
    """
    Draws bounding boxes, labels, and estimated distance on the frame.
    """
    for box in detections:
        metadata = get_detection_metadata(box)
        x1, y1, x2, y2 = metadata["coords"]
        label = f"Pothole: {metadata['conf']:.2f} | Dist: {metadata['distance']}m"
        color = metadata["color"]
        
        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x1, y1 - 25), (x1 + w, y1), color, -1)
        
        # Put text
        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Display severity level
        cv2.putText(frame, f"STATUS: {metadata['severity']}", (x1, y2 + 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return frame
