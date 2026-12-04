#!/usr/bin/env python3
import cv2
import time
import numpy as np
import sys

# Importation de tes modules
try:
    from algorithm.lidar_reader import RPLidarReader
    from car_tracker import CarTracker
    from sensor_fusion import SensorFusion 
except ImportError as e:
    print(f"Erreur d'import : {e}")
    print("Vérifie que 'car_tracker.py', 'sensor_fusion.py' et 'algorithm/lidar_reader.py' sont bien présents.")
    sys.exit(1)

def main():
    print("=== TEST EN DIRECT : FUSION CAMERA + LIDAR (PC Webcam) ===")

    # --- 1. CONFIGURATION ---
    CAMERA_WIDTH = 640
    CAMERA_HEIGHT = 480
    LIDAR_OFFSET_DEG = 0
    CAMERA_FOV = 120

    # L'ID de la camera peut-être passé en argument, par défaut 0
    camera_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    # --- 2. INITIALISATION LIDAR ---
    print("[1/3] Démarrage du LiDAR sur /dev/ttyUSB0...")
    try:
        lidar = RPLidarReader(port="/dev/ttyUSB0")
        time.sleep(2) # Laisser le temps au moteur de tourner
    except Exception as e:
        print(f"Erreur LiDAR: {e}\n(Assurez-vous que le LiDAR est branché à votre PC sur un port USB)")
        return

    # --- 3. INITIALISATION CAMERA ---
    print(f"[2/3] Démarrage de la Caméra USB (ID: {camera_id})...")
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"Erreur : Impossible d'ouvrir la caméra (ID: {camera_id})")
        lidar.stop()
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    # --- 4. INITIALISATION INTELLIGENCE ARTIFICIELLE ---
    print("[3/3] Chargement du Tracker (YOLO NCNN optimisé / PyTorch Fallback)...")
    tracker = CarTracker(
        model_path="nn/yolov8n_ncnn_model",   # Modèle NCNN natif pour le Pi
        use_ncnn=True,             # Sur PC, si NCNN plante, ça basculera automatiquement sur PyTorch !
        camera_fov=CAMERA_FOV,
        conf_threshold=0.4
    )

    print("\n>>> SYSTÈME OPÉRATIONNEL. Appuie sur 'q' pour quitter.\n")

    try:
        while True:
            loop_start = time.time()

            # A. CAPTURE IMAGE
            ret, frame = cap.read()
            if not ret:
                print("Erreur de flux vidéo.")
                break
                
            # Forcer la taille si la caméra ignore CAP_PROP
            if frame.shape[1] != CAMERA_WIDTH or frame.shape[0] != CAMERA_HEIGHT:
                frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))

            # B. CAPTURE LIDAR
            # RPLidarReader sort des mètres
            lidar_meters = lidar.get_lidar_data()
            
            # C. CONVERSION D'UNITÉS
            # CarTracker attend des millimètres
            lidar_mm = lidar_meters * 1000.0

            # D. TRACKING & FUSION
            tracked_cars = tracker.detect_and_track(frame, lidar_data=lidar_mm)

            # E. DESSIN & AFFICHAGE
            display_frame = tracker.draw_tracking(frame, tracked_cars)

            # Visualisation brute du point central LiDAR pour débug
            center_dist = lidar_meters[int(90 + LIDAR_OFFSET_DEG) % 360]
            if center_dist > 0:
                cv2.putText(display_frame, f"Lidar Center: {center_dist:.2f}m", (10, 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # Calcul FPS
            fps = 1.0 / (time.time() - loop_start)
            cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, CAMERA_HEIGHT - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.imshow("Live Fusion Test (PC/Webcam)", display_frame)

            # F. SORTIE CONSOLE
            closest = tracker.get_closest_car()
            if closest:
                print(f"\r[VOITURE] ID:{closest.track_id} | Dist:{closest.distance:.2f}m | Vit:{closest.speed if closest.speed else 0:.1f} m/s   ", end="")
            else:
                print(f"\r[RECHERCHE] En attente de cible...                                ", end="")

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\nArrêt par l'utilisateur.")
    except Exception as e:
        print(f"\nErreur critique: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\nArrêt des capteurs...")
        lidar.stop()
        cap.release()
        cv2.destroyAllWindows()
        print("Système arrêté.")

if __name__ == "__main__":
    main()
