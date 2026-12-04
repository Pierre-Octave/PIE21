#!/usr/bin/env python3
import cv2
import time
import numpy as np
import sys
from picamera2 import Picamera2

# Set to True when running on headless Raspberry Pi (no display)
# When True, saves frames to disk instead of showing them
HEADLESS_MODE = False  # Change to True for headless operation
SAVE_INTERVAL = 5  # Save frame every N seconds in headless mode

# Importation de tes modules
try:
    from algorithm.lidar_reader import RPLidarReader
    from car_tracker import CarTracker
    # SensorFusion est optionnel si tu utilises seulement CarTracker, 
    # mais je l'inclus pour montrer comment l'intégrer si besoin.
    from sensor_fusion import SensorFusion 
except ImportError as e:
    print(f"Erreur d'import : {e}")
    print("Vérifie que 'car_tracker.py', 'sensor_fusion.py' et 'algorithm/lidar_reader.py' sont bien présents.")
    sys.exit(1)

def main():
    print("=== TEST EN DIRECT : FUSION CAMERA + LIDAR (Pi 5) ===")

    # --- 1. CONFIGURATION (A ajuster selon ton calibrage) ---
    CAMERA_WIDTH = 640
    CAMERA_HEIGHT = 480
    # IMPORTANT : Mets ici la valeur trouvée avec ton script de calibration !
    # Si ton script de calibration disait "0°" quand l'objet est au centre, mets -90 ici (car le tracker suppose 90° = avant).
    LIDAR_OFFSET_DEG = 0 #TODO
    CAMERA_FOV = 120  # Pi Camera v2 standard. 120 quand nous aurons la wideangle.

    # --- 2. INITIALISATION LIDAR ---
    print("[1/3] Démarrage du LiDAR sur /dev/ttyUSB0...")
    try:
        lidar = RPLidarReader(port="/dev/ttyUSB0")
        time.sleep(2) # Laisser le temps au moteur de tourner
    except Exception as e:
        print(f"Erreur LiDAR: {e}")
        return

    # --- 3. INITIALISATION CAMERA ---
    print("[2/3] Démarrage de la Caméra...")
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "RGB888"}
    )
    picam2.configure(config)
    picam2.start()

    # --- 4. INITIALISATION INTELLIGENCE ARTIFICIELLE ---
    print("[3/3] Chargement du Tracker (YOLO)...")
    tracker = CarTracker(
        model_path="nn/yolov8n_ncnn_model", # Vérifie ce chemin !
        use_ncnn=True,                      # Plus rapide sur Pi
        camera_fov=CAMERA_FOV,
        conf_threshold=0.4
    )
    
    # (Optionnel) Initialisation du module de fusion dédié si tu veux l'utiliser pour les murs
    fusion_module = SensorFusion(
        camera_fov=CAMERA_FOV,
        camera_resolution=(CAMERA_WIDTH, CAMERA_HEIGHT),
        lidar_offset=LIDAR_OFFSET_DEG
    )

    if HEADLESS_MODE:
        print("\n>>> SYSTÈME OPÉRATIONNEL (MODE HEADLESS)")
        print("    Appuie sur Ctrl+C pour quitter.")
        print(f"    Les frames seront sauvegardées toutes les {SAVE_INTERVAL} secondes.\n")
    else:
        print("\n>>> SYSTÈME OPÉRATIONNEL. Appuie sur 'q' pour quitter.\n")

    last_save_time = 0
    try:
        while True:
            loop_start = time.time()

            # A. CAPTURE IMAGE
            frame = picam2.capture_array()
            # OpenCV utilise BGR, Picamera2 sort du RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            # Retourner l'image si la caméra est montée à l'envers
            frame = cv2.flip(frame, 0)
            frame = cv2.flip(frame, 1)

            # B. CAPTURE LIDAR
            # Rappel : RPLidarReader donne des mètres.
            lidar_meters = lidar.get_lidar_data()
            
            # C. CONVERSION D'UNITÉS CRITIQUE
            # Ton CarTracker attend des MILLIMÈTRES (car il fait /1000 dedans)
            lidar_mm = lidar_meters * 1000.0

            # D. TRACKING & FUSION (Voitures)
            # Cette fonction fait tout : détection YOLO + lecture LiDAR correspondante
            tracked_cars = tracker.detect_and_track(frame, lidar_data=lidar_mm)

            # E. DESSIN & AFFICHAGE
            # Utilise la fonction de dessin intégrée à ton tracker
            display_frame = tracker.draw_tracking(frame, tracked_cars)

            # (Optionnel) Visualisation brute du point central LiDAR pour débug
            # Cela affiche un petit cercle vert là où le LiDAR "regarde" tout droit
            center_dist = lidar_meters[int(90 + LIDAR_OFFSET_DEG) % 360]
            if center_dist > 0:
                cv2.putText(display_frame, f"Lidar Center: {center_dist:.2f}m", (10, 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # Calcul FPS
            fps = 1.0 / (time.time() - loop_start)
            cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, CAMERA_HEIGHT - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # E2. DISPLAY OR SAVE
            if not HEADLESS_MODE:
                cv2.imshow("Live Fusion Test", display_frame)
            else:
                # In headless mode, save periodic snapshots
                current_time = time.time()
                if current_time - last_save_time >= SAVE_INTERVAL:
                    timestamp = int(current_time)
                    filename = f"fusion_snapshot_{timestamp}.jpg"
                    cv2.imwrite(filename, display_frame)
                    print(f"\n[SNAPSHOT] Saved: {filename}")
                    last_save_time = current_time

            # F. SORTIE CONSOLE
            closest = tracker.get_closest_car()
            if closest:
                print(f"\r[VOITURE] ID:{closest.track_id} | Dist:{closest.distance:.2f}m | Vit:{closest.speed if closest.speed else 0:.1f} m/s   ", end="")
            else:
                print(f"\r[RECHERCHE] En attente de cible...                                ", end="")

            # Handle quit key (only in non-headless mode)
            if not HEADLESS_MODE:
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                # Small delay in headless mode
                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nArrêt par l'utilisateur.")
    except Exception as e:
        print(f"\nErreur critique: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\nArrêt des capteurs...")
        lidar.stop()
        picam2.stop()
        if not HEADLESS_MODE:
            cv2.destroyAllWindows()
        print("Système arrêté.")

if __name__ == "__main__":
    main()