"""
voiture_algorithm_vision.py
---------------------------
Subclass of VoitureAlgorithm that adds adversarial vehicle detection
via deep learning (YOLOv8 / NCNN via CarTracker).

NO existing files are modified.

To use this version instead of the original, replace in main.py:

    from algorithm.voiture_algorithm import VoitureAlgorithm
    algorithm = VoitureAlgorithm(...)

with:

    from algorithm.voiture_algorithm_vision import VoitureAlgorithmVision
    algorithm = VoitureAlgorithmVision(...)

Everything else (interfaces, config, arguments) stays identical.
"""

import time
from typing import Optional

import numpy as np

from algorithm.voiture_algorithm import VoitureAlgorithm
from algorithm.control_camera import extract_info, DetectionStatus
from algorithm.control_direction import compute_steer_from_lidar, shrink_space
from algorithm.control_speed import compute_speed
from algorithm.vehicle_detector_vision import VehicleDetector
from config_loader import ConfigLoader, get_config


class VoitureAlgorithmVision(VoitureAlgorithm):
    """
    Extends VoitureAlgorithm with adversarial vehicle detection.

    Modifications in run_step() (no original lines deleted):
    - After computing `target_speed`, multiply by a `speed_factor`
      provided by VehicleDetector (between 0.0 and 1.0).
    - If the factor is 0.0 (vehicle very close), brake immediately.
    - Inline detection, one YOLOv8 inference every `vision_every_n` frames.

    Additional parameters (all optional with default values):
        vision_enable       (bool) : enable/disable vision (default True)
        vision_conf_thr     (float): YOLOv8 confidence threshold (default 0.25)
        vision_camera_fov   (float): camera field of view °  (default 120.0)
        vision_stop_dist    (float): stop distance (m)          (default 0.25)
        vision_slow_dist    (float): slow-down distance (m) (default 0.60)
        vision_every_n      (int)  : inference 1 frame / N      (default 3)
        vision_model_path   (str)  : NCNN model path          (auto-detected)
        vision_use_ncnn     (bool) : True=NCNN, False=PyTorch    (default True)
    """

    def __init__(
        self,
        *args,
        vision_enable:     bool  = True,
        vision_conf_thr:   float = 0.25,
        vision_camera_fov: float = 120.0,
        vision_stop_dist:  float = 0.25,
        vision_slow_dist:  float = 0.60,
        vision_every_n:    int   = 3,
        vision_model_path: Optional[str] = None,
        vision_use_ncnn:   bool  = True,
        **kwargs,
    ):
        # ── Parent initialization (existing behavior intact) ────────────────
        super().__init__(*args, **kwargs)

        # ── Vehicle detector ────────────────────────────────────────────────
        self._detector: Optional[VehicleDetector] = None

        if vision_enable:
            # Read parameters from config if defined
            cfg_vision = getattr(self.config, 'vision', None)

            def _v(attr, default):
                return getattr(cfg_vision, attr, default) if cfg_vision else default

            conf_thr   = _v('conf_threshold', vision_conf_thr)
            cam_fov    = _v('camera_fov',     vision_camera_fov)
            stop_dist  = _v('stop_distance',  vision_stop_dist)
            slow_dist  = _v('slow_distance',  vision_slow_dist)
            use_ncnn   = _v('use_ncnn',       vision_use_ncnn)
            every_n    = _v('every_n_frames', vision_every_n)
            model_path = vision_model_path or _v('model_path', None)

            detector_kwargs = dict(
                conf_threshold = conf_thr,
                camera_fov     = cam_fov,
                stop_distance  = stop_dist,
                slow_distance  = slow_dist,
                every_n_frames = every_n,
                use_ncnn       = use_ncnn,
            )
            if model_path:
                detector_kwargs['model_path'] = model_path

            self._detector = VehicleDetector(**detector_kwargs)

            if self._detector.available:
                self.logger.info(
                    "[VisionAlgo] Adversary detection ENABLED — "
                    f"stop={stop_dist}m, slow={slow_dist}m, "
                    f"1/{every_n} frames."
                )
            else:
                self.logger.warning(
                    "[VisionAlgo] VehicleDetector created but tracker unavailable. "
                    "Detection disabled."
                )
                self._detector = None
        else:
            self.logger.info("[VisionAlgo] Adversary detection DISABLED (vision_enable=False).")

    # ─────────────────────────────────────────────────────────────────────────
    # run_step — override
    # ─────────────────────────────────────────────────────────────────────────

    def run_step(self):
        """
        Extended control loop.

        Original logic preserved in its entirety.
        Only addition: after computing `target_speed`, apply the
        speed factor provided by the vehicle detector.
        """
        start_time = time.time()
        raw_lidar        = self.lidar.get_lidar_data()
        ultrasonic_data  = self.ultrasonic.get_ultrasonic_data()
        current_speed    = self.speed.get_speed()
        battery_level    = self.battery.get_battery_voltage()

        # 1. Collision detection (locked wheel) ─────────────────────────────
        if self.detect_wheel_stopped_collision():
            self.logger.debug("Collision maneuver executed, skipping rest of cycle.")
            return

        # 2. Capture single frame (reused by both modules) ──────────────────
        frame = self.camera.get_camera_frame()

        # 3. Wall color analysis (original behavior) ────────────────────────
        avg_r, avg_g, ratio_r, ratio_g, detection_status, processing_results = \
            extract_info(frame, *self.camera.get_resolution())
        self.last_camera_results = processing_results

        # 4. U-turn ─────────────────────────────────────────────────────────
        if self.maneuver_u_turn(detection_status, ratio_r, ratio_g):
            self.logger.debug("[Run Step] Detected need for U-turn, executing reversing direction.")
            self.reversing_direction(ratio_r, ratio_g)
            return

        # 5. Direction/speed calculation (LiDAR) ────────────────────────────
        shrinked     = shrink_space(raw_lidar)
        steer, target_angle, filtered_dist, filtered_angles = compute_steer_from_lidar(shrinked, raw_lidar)
        self.last_lidar_results = {'filtered_dist': filtered_dist, 'filtered_angles': filtered_angles}
        target_speed = compute_speed(shrinked, target_angle)

        # 6. Camera override if single wall visible ─────────────────────────
        # Convention: Angle POSITIVE = LEFT | Angle NEGATIVE = RIGHT

        # Case 1: Only LEFT wall visible. Should steer RIGHT (negative).
        # If LiDAR wrongly steers left (> 0), override to RIGHT!
        if detection_status == DetectionStatus.LEFT_WALL_VISIBLE and target_angle > 0:
            self.logger.debug("Override: ONLY LEFT WALL seen but LiDAR steers left. Overriding to RIGHT.")
            steer = -30
            target_angle = -30

        # Case 2: Only RIGHT wall visible. Should steer LEFT (positive).
        # If LiDAR wrongly steers right (< 0), override to LEFT!
        elif detection_status == DetectionStatus.RIGHT_WALL_VISIBLE and target_angle < 0:
            self.logger.debug("Override: ONLY RIGHT WALL seen but LiDAR steers right. Overriding to LEFT.")
            steer = 30
            target_angle = 30

        # 7. Front wall proximity check ─────────────────────────────────────
        if self.check_proximity_to_wall():
            self.logger.debug("Wall proximity maneuver executed, skipping speed/steer apply.")
            return

        # 8. ── NEW: Adversarial vehicle detection ──────────────────────────
        if self._detector is not None:
            # Pass target_angle (LiDAR) for cone filtering
            speed_factor = self._detector.update(frame, raw_lidar, target_angle)

            if speed_factor is not None:
                if speed_factor == 0.0:
                    # Emergency braking: stop immediately, wheels straight
                    self.logger.debug(
                        "[VisionAlgo] BRAKING — adversarial vehicle very close."
                    )
                    self.motor.set_speed(0)
                    self.steer.set_steering_angle(steer)
                    return
                elif speed_factor < 1.0:
                    target_speed *= speed_factor
                    self.logger.debug(
                        f"[VisionAlgo] Vision slowdown : "
                        f"speed × {speed_factor:.2f} → {target_speed:.3f}"
                    )
        # ─────────────────────────────────────────────────────────────────────

        # 9. Final application
        self.steer.set_steering_angle(steer)
        self.motor.set_speed(target_speed)

        end_time  = time.time()
        loop_time = (end_time - start_time) * 1_000_000
        self.logger.debug(
            f"Loop time: {loop_time:.0f} us, "
            f"Target Angle: {target_angle:.1f}, "
            f"Current Speed: {current_speed:.2f} m/s, "
            f"Ultrasonic: {ultrasonic_data}, "
            f"Battery: {battery_level}V"
        )

        # Dynamic terminal display
        print(f"\r[ETAT VOITURE] Couleurs: {detection_status.name:23} | Consigne Angle: {target_angle:5.1f}° | Dir: {steer:5.1f}° | Vit: {current_speed:4.2f} m/s | Consigne Mot: {target_speed:5.2f}", end="", flush=True)