#!/usr/bin/env python3
import cv2
import numpy as np
import time
import sys
from picamera2 import Picamera2

# Set to True when running on headless Raspberry Pi (no display)
# When True, saves frames to disk instead of showing them
HEADLESS_MODE = False  # Change to True for headless operation

# Import your existing LiDAR reader
# Make sure this file is in the python path or same directory
try:
    from algorithm.lidar_reader import RPLidarReader
except ImportError:
    print("Error: Could not import RPLidarReader. Make sure 'algorithm/lidar_reader.py' exists.")
    sys.exit(1)

def main():
    print("--- Sensor Calibration Tool (Pi 5) ---")
    print("1. Place an object (like a box) ~1 meter directly in front of the camera.")
    print("2. Align the object with the GREEN CENTER LINE on the screen.")
    print("3. Read the 'Detected Angle' - this is your LIDAR OFFSET.")
    print("------------------------------------------")

    # 1. Initialize Camera (Pi 5 specific)
    print("Initializing Camera...")
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"size": (640, 480), "format": "RGB888"}
    )
    picam2.configure(config)
    picam2.start()
    
    # 2. Initialize LiDAR
    print("Initializing LiDAR...")
    lidar = RPLidarReader(port="/dev/ttyUSB0")
    
    # Wait for spin up
    time.sleep(2)

    try:
        while True:
            # --- CAMERA ---
            frame = picam2.capture_array()
            # Flip if needed (Pi camera often needs this)
            frame = cv2.flip(frame, 0) 
            frame = cv2.flip(frame, 1)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            height, width = frame.shape[:2]
            center_x = width // 2

            # --- LIDAR ---
            # Get data (in Meters)
            lidar_data = lidar.get_lidar_data()
            
            # Find the closest point in the front 180 degrees
            # We ignore points behind the car to avoid detecting the car itself
            # Front is typically roughly index 0 to 90 and 270 to 359
            
            min_dist = float('inf')
            closest_angle = -1
            
            # Search relevant sectors (e.g., front 60 degrees for calibration)
            # Adjust these ranges if your lidar is mounted backwards
            search_indices = list(range(0, 30)) + list(range(330, 360))
            
            valid_points = 0
            
            for i in range(360):
                dist = lidar_data[i]
                if dist > 0.1 and dist < 2.0: # Only look for objects 10cm to 2m away
                    valid_points += 1
                    if dist < min_dist:
                        min_dist = dist
                        closest_angle = i

            # --- VISUALIZATION ---
            
            # Draw Center Line (Target)
            cv2.line(frame, (center_x, 0), (center_x, height), (0, 255, 0), 2)
            
            info_text = "Align Object Here"
            cv2.putText(frame, info_text, (center_x - 60, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Display LiDAR Info
            if closest_angle != -1:
                # Calculate the raw offset
                # If the object is at center, this angle IS your offset
                
                # Handle the wrap-around (350 deg is -10 deg)
                if closest_angle > 180:
                    display_angle = closest_angle - 360
                else:
                    display_angle = closest_angle
                    
                text_angle = f"LiDAR Sees Object at: {closest_angle}° ({display_angle}°)"
                text_dist = f"Distance: {min_dist:.3f} m"
                
                cv2.putText(frame, text_angle, (10, height - 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, text_dist, (10, height - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                           
                print(f"\rClosest Object: {closest_angle}° | Distance: {min_dist:.2f}m    ", end="")
            else:
                cv2.putText(frame, "No object detected in range", (10, height - 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Display or save frame based on mode
            if not HEADLESS_MODE:
                cv2.imshow("Calibration Tool", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                # In headless mode, save periodic snapshots
                # Press Ctrl+C to exit
                if int(time.time()) % 5 == 0:  # Save every 5 seconds
                    timestamp = int(time.time())
                    filename = f"calibration_snapshot_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"\nSnapshot saved: {filename}")
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        lidar.stop()
        picam2.stop()
        if not HEADLESS_MODE:
            cv2.destroyAllWindows()
        print("\nCalibration tool stopped.")

if __name__ == "__main__":
    main()