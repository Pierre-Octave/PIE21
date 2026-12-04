#!/usr/bin/env python3
import sys
import cv2
import numpy as np
from config_loader import get_config
from algorithm.control_camera import extract_info, create_overlay_visualization

def rotate_image(image, rotation):
    """Applique la rotation (en degrés) à l'image."""
    if rotation == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif rotation == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    elif rotation == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        return image

def main():
    print("Initialisation des configurations...")
    try:
        config = get_config().camera
    except Exception as e:
        print(f"Erreur de configuration : {e}")
        return

    # L'ID de la camera peut-être passé en argument, par défaut 0
    camera_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"Erreur : Impossible d'ouvrir la caméra (ID: {camera_id})")
        sys.exit(1)

    # Essayer de forcer la résolution matérielle de la caméra (inspiré de camera_gui.py)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)

    print(f"Caméra ouverte. Paramètres cibles : {config.width}x{config.height}, rotation={config.rotation} degrés.")
    print("Fenêtres visuelles vont s'ouvrir. Appuyez sur 'q' pour quitter.")

    cv2.namedWindow("Camera - Live Output", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Mask - Red", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Mask - Green", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erreur lors de la lecture du flux vidéo. Fin.")
            break

        # Redimensionnement forcé si la caméra ne respecte pas CAP_PROP
        if frame.shape[1] != config.width or frame.shape[0] != config.height:
            frame = cv2.resize(frame, (config.width, config.height))

        # Application de la rotation pour match l'orientation sur le chassis du véhicule
        frame = rotate_image(frame, config.rotation)

        # Le véhicule utilise cv2.COLOR_RGB2HSV dans l'extract_info.
        # Mais OpenCV cv2.VideoCapture().read() donne toujours une image en BGR!
        # On doit donc d'abord convertir BGR vers RGB pour respecter le flux original.
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Lancement de l'algorithme "exact" qui sera lu par la voiture
        result = extract_info(frame_rgb, config.width, config.height)
        if len(result) == 5:
            avg_r, avg_g, ratio_r, ratio_g, detection_status = result
            processing_results = {}
        else:
            avg_r, avg_g, ratio_r, ratio_g, detection_status, processing_results = result

        
        # Récupération des données générées pour l'interface homme-machine
        mask_r = processing_results.get('mask_r')
        mask_g = processing_results.get('mask_g')

        # Visualisation temps réel
        if mask_r is not None and mask_g is not None:
             # On passe frame_rgb car create_overlay_visualization s'attend à du RGB, puis on le repasse en BGR pour imshow
             vis_frame = create_overlay_visualization(frame_rgb, mask_r, mask_g, avg_r, avg_g, detection_status)
             if vis_frame is not None:
                 cv2.imshow("Camera - Live Output", cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR))
             else:
                 cv2.imshow("Camera - Live Output", frame)
                 
             cv2.imshow("Mask - Red", mask_r)
             cv2.imshow("Mask - Green", mask_g)
        else:
             cv2.imshow("Camera - Live Output", frame)

        # Affichage du statut en log terminal effaçable (update sur la mm ligne)
        status_text = getattr(detection_status, 'name', str(detection_status))
        sys.stdout.write(f"\rStatus : {status_text:25} | Rouge: {ratio_r:5.1f}% | Vert: {ratio_g:5.1f}%")
        sys.stdout.flush()

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    print("\nFermeture des fenêtres...")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
