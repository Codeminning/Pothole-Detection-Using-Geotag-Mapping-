import csv
import os
from datetime import datetime

class PotholeLogger:
    def __init__(self, filename="pothole_logs.csv"):
        self.filename = filename
        self._init_file()

    def _init_file(self):
        """Initializes the CSV file with headers if it doesn't exist."""
        if not os.path.exists(self.filename):
            with open(self.filename, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(["Timestamp", "Latitude", "Longitude", "Confidence", "Distance(m)", "Severity"])

    def log_detection(self, lat, lon, conf, distance, severity):
        """Logs a single detection event."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.filename, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([timestamp, lat, lon, f"{conf:.2f}", f"{distance:.2f}", severity])
        print(f"Logged: {severity} pothole at {lat}, {lon}")
