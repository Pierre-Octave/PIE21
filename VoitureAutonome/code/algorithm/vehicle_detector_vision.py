"""
vehicle_detector_vision.py
--------------------------
Wrapper léger autour de `nn_vision_code/car_tracker.py` pour
l'intégrer dans le pipeline `code/algorithm/` sans modifier
aucun fichier existant.

Utilisation :
    detector = VehicleDetector(config)
    speed_factor = detector.update(frame, lidar_data)
    target_speed *= speed_factor
"""

import os
import sys
import logging
from typing import Optional

import numpy as np

# ── Chemins ──────────────────────────────────────────────────────────────────
_HERE     = os.path.dirname(os.path.abspath(__file__))          # code/algorithm/
_CODE_DIR = os.path.abspath(os.path.join(_HERE, ".."))          # code/
_ROOT_DIR = os.path.abspath(os.path.join(_CODE_DIR, ".."))      # VoitureAutonome/
_NN_DIR   = os.path.join(_ROOT_DIR, "nn_vision_code")           # nn_vision_code/

# Chemin par défaut vers le modèle NCNN (relatif à la racine du projet)
_DEFAULT_MODEL_PATH = os.path.join(_NN_DIR, "nn", "yolov8n_ncnn_model")
_DEFAULT_NCNN_PT    = os.path.join(_NN_DIR, "nn", "yolov8n.pt")


def _ncnn_model_available(model_dir: str) -> bool:
    """Vérifie que les deux fichiers NCNN obligatoires sont présents."""
    param = os.path.join(model_dir, "model.ncnn.param")
    bin_  = os.path.join(model_dir, "model.ncnn.bin")
    return os.path.isfile(param) and os.path.isfile(bin_)


class VehicleDetector:
    """
    Détecte les véhicules adverses avec YOLOv8 (NCNN ou PyTorch).

    Charge CarTracker de nn_vision_code et expose une interface simple :

        speed_factor = detector.update(frame, lidar_data)
          → 0.0  : stop d'urgence (voiture très proche)
          → 0..1 : ralentissement proportionnel
          → 1.0  : vitesse normale (aucun véhicule / hors range)
          → None : détecteur non disponible (dégradation gracieuse)

    Args:
        conf_threshold   : seuil de confiance YOLOv8 (0–1)
        camera_fov       : champ de vision caméra en degrés
        stop_distance    : distance (m) en dessous de laquelle on freine à 0
        slow_distance    : distance (m) en dessous de laquelle on ralentit progressivement
        model_path       : chemin vers le dossier du modèle NCNN
        use_ncnn         : True → NCNN (rapide, Raspberry Pi), False → PyTorch
        every_n_frames   : ne fait l'inférence qu'1 frame sur N (performance)
    """

    def __init__(
        self,
        conf_threshold: float = 0.25,
        camera_fov:     float = 120.0,
        stop_distance:  float = 0.25,
        slow_distance:  float = 0.60,
        model_path:     Optional[str] = None,
        use_ncnn:       bool  = True,
        every_n_frames: int   = 3,
    ):
        self.logger         = logging.getLogger(__name__)
        self.stop_distance  = stop_distance
        self.slow_distance  = slow_distance
        self.every_n_frames = every_n_frames

        self._tracker          = None  # CarTracker instance (None = unavailable)
        self._last_speed_factor: float = 1.0   # dernier résultat mis en cache
        self._frame_counter:    int   = 0

        # ── Injection du chemin nn_vision_code ────────────────────────────
        if model_path is None:
            model_path = _DEFAULT_MODEL_PATH
            
        if _NN_DIR not in sys.path:
            sys.path.insert(0, _NN_DIR)

        # ── Chargement du CarTracker ──────────────────────────────────────
        try:
            from car_tracker import CarTracker  # type: ignore[import]

            # Si NCNN demandé, vérifier que les fichiers existent
            if use_ncnn and not _ncnn_model_available(model_path):
                self.logger.warning(
                    f"[VehicleDetector] Modèle NCNN non trouvé dans '{model_path}', "
                    "fallback PyTorch (.pt)."
                )
                use_ncnn   = False
                model_path = _DEFAULT_NCNN_PT

            self._tracker = CarTracker(
                model_path      = model_path,
                use_ncnn        = use_ncnn,
                conf_threshold  = conf_threshold,
                camera_fov      = camera_fov,
            )
            backend = "NCNN" if use_ncnn else "PyTorch"
            self.logger.info(
                f"[VehicleDetector] CarTracker initialisé ({backend}), "
                f"stop={stop_distance}m, slow={slow_distance}m, "
                f"1 frame / {every_n_frames}."
            )

        except Exception as exc:
            self.logger.warning(
                f"[VehicleDetector] Impossible de charger CarTracker : {exc}. "
                "Détection de véhicules désactivée."
            )
            self._tracker = None

    # ─────────────────────────────────────────────────────────────────────────
    # Interface publique
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def available(self) -> bool:
        """True si le tracker a été chargé avec succès."""
        return self._tracker is not None

    def update(
        self,
        frame,
        lidar_data: Optional[np.ndarray] = None,
        target_angle: float = 0.0,
    ) -> Optional[float]:
        """
        Lance la détection (1 frame sur `every_n_frames`) et retourne
        le facteur de vitesse à appliquer.

        Filtres appliqués :
        - Distance <= 3.0 m
        - Cône de trajectoire : abs(angle_voiture - target_angle) <= 10°

        Returns:
            float 0.0–1.0  si le détecteur est disponible
            None           si le détecteur est non disponible (mode dégradé)
        """
        if self._tracker is None:
            return None

        self._frame_counter += 1

        # Réutiliser le dernier résultat si ce n'est pas la bonne frame
        if self._frame_counter % self.every_n_frames != 0:
            return self._last_speed_factor

        # ── Inférence ────────────────────────────────────────────────────
        try:
            self._tracker.detect_and_track(frame, lidar_data)
        except Exception as exc:
            self.logger.debug(f"[VehicleDetector] Erreur inférence : {exc}")
            return self._last_speed_factor

        # ── Filtrage Cône + Distance ──────────────────────────────────────
        frame_width = frame.shape[1]
        valid_cars = []

        for car in self._tracker.tracked_cars.values():
            if car.lost or car.distance is None:
                continue

            # 1. Filtre Distance (3 mètres max)
            if car.distance > 3.0:
                continue

            # 2. Filtre Cône (± 10° autour de target_angle)
            # Calcul de l'angle de la voiture par rapport au centre de l'image
            bbox_center_x = (car.bbox[0] + car.bbox[2]) / 2.0
            normalized_x  = (bbox_center_x / frame_width) - 0.5
            car_angle     = normalized_x * self._tracker.camera_fov

            # Comparaison avec target_angle
            if abs(car_angle - target_angle) > 10.0:
                continue

            valid_cars.append(car)

        # ── Sélection du véhicule le plus proche parmi les valides ────────
        if not valid_cars:
            self._last_speed_factor = 1.0
            return 1.0

        closest = min(valid_cars, key=lambda c: c.distance)
        dist = closest.distance

        self.logger.debug(
            f"[VehicleDetector] Véhicule CIBLE #{closest.track_id} "
            f"à {dist:.2f} m (angle={car_angle:.1f}°, target={target_angle:.1f}°)"
        )

        # ── Calcul du facteur de vitesse ──────────────────────────────────
        if dist <= self.stop_distance:
            factor = 0.0
            self.logger.debug(f"[VehicleDetector] STOP — véhicule cible à {dist:.2f} m")

        elif dist < self.slow_distance:
            # Ralentissement linéaire entre stop_distance et slow_distance
            ratio  = (dist - self.stop_distance) / (self.slow_distance - self.stop_distance)
            factor = max(0.2, ratio)   # plancher à 20 % de la vitesse nominale
            self.logger.debug(
                f"[VehicleDetector] Ralentissement → facteur {factor:.2f} "
                f"(dist={dist:.2f} m)"
            )

        else:
            factor = 1.0

        self._last_speed_factor = factor
        return factor

    def draw(self, frame, tracked_cars=None):
        """
        (Optionnel) Annotation visuelle sur la frame pour debug.
        Si tracked_cars est None, utilise les tracks internes.
        """
        if self._tracker is None or frame is None:
            return frame
        cars = tracked_cars if tracked_cars is not None else list(self._tracker.tracked_cars.values())
        return self._tracker.draw_tracking(frame, cars)
