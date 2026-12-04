"""
test_vision_standalone.py
-------------------------
Script de test isolé pour valider le tracking de véhicules (YOLOv8/NCNN)
avec fusion LiDAR, sans lancer tout l'algorithme de conduite.

Usage:
    python3 test_vision_standalone.py                     # matériel réel
    python3 test_vision_standalone.py --simulation        # mode simulé
"""

import os
import sys

if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

import time
import cv2
import numpy as np
import argparse

# Ajouter le chemin actuel pour importer les modules du dossier code/
sys.path.append(os.getcwd())

from config_loader import get_config
from algorithm.vehicle_detector_vision import VehicleDetector
from interface_camera import RealCameraInterface
from interface_lidar import RPLidarReader
from algorithm.interfaces import MockCameraInterface, MockLiDarInterface

def main():
    parser = argparse.ArgumentParser(description="Standalone Vision & Lidar Tracking Test")
    parser.add_argument("--simulation", action="store_true", help="Run in simulation mode")
    parser.add_argument("--no-gui", action="store_true", help="Disable OpenCV window")
    parser.add_argument("--config", type=str, default="new-config.json", help="Path to config file")
    args = parser.parse_args()

    # 1. Configuration
    config = get_config(args.config)
    print(f"--- Testing Vision Standalone ({'SIMULATION' if args.simulation else 'REAL'}) ---")

    # 2. Interfaces
    if args.simulation:
        camera = MockCameraInterface()
        lidar = MockLiDarInterface()
    else:
        camera = RealCameraInterface()
        lidar = RPLidarReader(port=config.lidar.port, baudrate=config.lidar.baudrate)

    # 3. Détecteur (utilise les paramètres du JSON)
    detector = VehicleDetector(
        conf_threshold = config.vision.conf_threshold,
        camera_fov     = config.vision.camera_fov,
        stop_distance  = config.vision.stop_distance,
        slow_distance  = config.vision.slow_distance,
        every_n_frames = 1, # Pour le test, on peut traiter chaque frame
        use_ncnn       = config.vision.use_ncnn,
        model_path     = config.vision.model_path
    )

    if not detector.available:
        print("[ERROR] VehicleDetector not available. Check model paths and dependencies.")
        return

    print("Starting loop. Press Ctrl+C to stop.")
    try:
        while True:
            start_time = time.time()

            # Capturer les données
            frame = camera.get_camera_frame()
            lidar_data = lidar.get_lidar_data()

            if frame is None:
                print("Waiting for camera frame...")
                time.sleep(0.1)
                continue

            # Update detector
            # On passe lidar_data pour la fusion distance
            # TODO: On pourrait simuler différents target_angle pour tester le cône
            speed_factor = detector.update(frame, lidar_data, target_angle=0.0)

            # Debug logs
            closest = detector._tracker.get_closest_car() if detector._tracker else None
            if closest:
                print(f"Distance: {closest.distance:.2f}m | "
                      f"Pos: {closest.position} | "
                      f"Speed Factor: {speed_factor:.2f}")
            else:
                print("No vehicle detected.")

            # Visualisation
            if not args.no_gui:
                vis_frame = detector.draw(frame)
                cv2.imshow("Vehicle Tracking Test", vis_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # Limiter à ~20 FPS pour ne pas saturer
            elapsed = time.time() - start_time
            sleep_time = max(0.01, 0.05 - elapsed)
            time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        if not args.simulation and hasattr(lidar, 'stop'):
            lidar.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
