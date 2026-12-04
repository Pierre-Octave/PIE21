#!/usr/bin/env python3
"""
Advanced Car Tracker with Speed Estimation and LiDAR Fusion
Optimized for 1/10 scale autonomous racing cars (CoVAPSy competition)

Features:
- ByteTrack integration via YOLOv8
- Speed estimation from tracking history
- LiDAR-camera sensor fusion
- Distance estimation (camera + LiDAR)
- Racing-specific tracking (close proximity, occlusions)
"""
import sys
import os

# Add parent dir to path to find algorithm.constants
_here = os.path.dirname(os.path.abspath(__file__))
_code = os.path.abspath(os.path.join(_here, '..', 'code'))
if _code not in sys.path:
    sys.path.insert(0, _code)
    
try:
    from config_loader import get_config
    _cfg = get_config()
    VISION_CONF_THRESHOLD = _cfg.vision.conf_threshold
    VISION_CAMERA_FOV = _cfg.vision.camera_fov
    # On utilise getattr pour éviter un crash si le champ n'existe pas encore dans config_loader
    VISION_BBOX_HEIGHT_TO_DISTANCE_K = getattr(_cfg.vision, 'bbox_height_to_dist_k', 80.0)
except Exception:
    # Fallback par défaut si config_loader n'est pas accessible ou mal configuré
    VISION_CONF_THRESHOLD = 0.25
    VISION_CAMERA_FOV = 120.0
    VISION_BBOX_HEIGHT_TO_DISTANCE_K = 80.0

import cv2
import numpy as np
import time
import os
from collections import deque
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class TrackedCar:
    """Represents a tracked car with full state information"""
    track_id: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    distance: Optional[float] = None  # meters
    speed: Optional[float] = None  # m/s (positive = approaching)
    position: str = "center"  # "left", "center", "right"
    age: int = 0  # frames since first detection
    time_since_update: int = 0  # frames since last detection
    lost: bool = False

    # History for speed estimation
    history: deque = field(default_factory=lambda: deque(maxlen=15))

    def update_history(self, timestamp: float, bbox: Tuple, distance: Optional[float]):
        """Add new observation to history"""
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        bbox_height = bbox[3] - bbox[1]

        self.history.append({
            'timestamp': timestamp,
            'bbox': bbox,
            'center': (center_x, center_y),
            'bbox_height': bbox_height,
            'distance': distance
        })

    def estimate_speed(self) -> Optional[float]:
        """
        Estimate speed from tracking history
        Returns: speed in m/s (positive = approaching, negative = moving away)
        """
        if len(self.history) < 3:
            return None

        # Use first and last observations
        first = self.history[0]
        last = self.history[-1]

        dt = last['timestamp'] - first['timestamp']
        if dt < 0.05:  # Less than 50ms
            return None

        # Method 1: Distance-based (if LiDAR available)
        if first['distance'] is not None and last['distance'] is not None:
            dd = last['distance'] - first['distance']
            # Negative dd = approaching (distance decreasing)
            speed = -dd / dt
            return speed

        # Method 2: Bbox height-based (visual scale change)
        # Larger bbox = closer car
        dh = last['bbox_height'] - first['bbox_height']
        # Approximate: speed ∝ rate of bbox height change
        # This is a rough estimate, needs calibration
        visual_speed = dh / dt / 10.0  # Scale factor (tune empirically)
        return visual_speed

    def get_position(self, frame_width: int) -> str:
        """Determine if car is left/center/right of frame"""
        center_x = (self.bbox[0] + self.bbox[2]) / 2

        left_third = frame_width / 3
        right_third = 2 * frame_width / 3

        if center_x < left_third:
            return "left"
        elif center_x > right_third:
            return "right"
        else:
            return "center"


class CarTracker:
    """
    Advanced car tracker for autonomous racing
    Combines YOLOv8 detection, ByteTrack, and LiDAR fusion
    """

    def __init__(self,
                 model_path: str,
                 use_ncnn: bool = True,
                 use_bytetrack: bool = False,
                 use_centroid: bool = False,
                 camera_fov: float = VISION_CAMERA_FOV,
                 conf_threshold: float = VISION_CONF_THRESHOLD,
                 nms_threshold: float = 0.45,
                 track_buffer: int = 30,
                 centroid_max_dist: int = 80):
        """
        Initialize car tracker

        Args:
            model_path: Path to YOLO model (PT or NCNN)
            use_ncnn: Use NCNN for faster inference
            use_bytetrack: Use ByteTrack instead of simple IoU (recommended for racing)
            use_centroid: Use centroid tracker instead of IoU (lighter than ByteTrack,
                          faster than IoU for very low car counts; mutually exclusive
                          with use_bytetrack — bytetrack takes priority)
            camera_fov: Camera field of view in degrees
            conf_threshold: Detection confidence threshold
            nms_threshold: NMS IoU threshold
            track_buffer: Frames to keep lost tracks
            centroid_max_dist: Max pixel distance for centroid matching (default 80 px)
        """
        self.use_ncnn = use_ncnn
        self.use_bytetrack = use_bytetrack and use_ncnn  # ByteTrack only for NCNN
        # Centroid is active only when ByteTrack is not (bytetrack takes priority)
        self.use_centroid = use_centroid and use_ncnn and not self.use_bytetrack
        self.camera_fov = camera_fov
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.track_buffer = track_buffer
        self.centroid_max_dist = centroid_max_dist

        # COCO vehicle class IDs: 2=car, 3=motorcycle, 5=bus, 7=truck
        self.vehicle_class_ids = [2, 3, 5, 7]

        # Initialize ByteTrack if requested
        if self.use_bytetrack:
            from bytetrack_ncnn import ByteTrackNCNN
            self.bytetracker = ByteTrackNCNN(
                track_buffer=track_buffer,
                high_conf_threshold=max(0.3, conf_threshold),
                low_conf_threshold=0.1,
                iou_threshold=0.3
            )
            print(f"Using ByteTrack for advanced tracking")
        elif self.use_centroid:
            print(f"Using centroid tracker (max_dist={centroid_max_dist} px)")

        # Load model
        if use_ncnn:
            try:
                from test_yolov8_ncnn import YoloV8NCNNDetector
                # Expect model_path to be directory with .param and .bin
                # Convert to absolute path for NCNN C++ backend
                print(f"Loading {model_path} for NCNN inference...")
                model_path_abs = os.path.abspath(model_path)
                param_path = os.path.join(model_path_abs, "model.ncnn.param")
                bin_path = os.path.join(model_path_abs, "model.ncnn.bin")
                self.detector = YoloV8NCNNDetector(param_path, bin_path)
                self.detector.set_conf_threshold(conf_threshold)
            except (ImportError, ModuleNotFoundError) as e:
                print(f"⚠️  NCNN not available ({e}), falling back to PyTorch...")
                self.use_ncnn = False
                from ultralytics import YOLO
                fallback_path = model_path if model_path.endswith('.pt') else 'yolov8n.pt'
                self.model = YOLO(fallback_path, task='detect', verbose=False)
        else:
            from ultralytics import YOLO
            self.model = YOLO(model_path, task='detect', verbose=False)

        # Tracking state
        self.tracked_cars: Dict[int, TrackedCar] = {}
        self.next_track_id = 1
        self.frame_count = 0

        # Calibration constants (tune these!)
        self.BBOX_HEIGHT_TO_DISTANCE_K = VISION_BBOX_HEIGHT_TO_DISTANCE_K  # K = height_pixels * distance_meters

    def detect_and_track(self,
                        frame: np.ndarray,
                        lidar_data: Optional[np.ndarray] = None) -> List[TrackedCar]:
        """
        Detect and track cars in frame

        Args:
            frame: Input image (BGR)
            lidar_data: Optional LiDAR distance array (360 degrees, mm)

        Returns:
            List of tracked cars with full state
        """
        self.frame_count += 1
        timestamp = time.time()
        frame_height, frame_width = frame.shape[:2]

        # Run detection
        if self.use_ncnn:
            # Apply heuristic filtering
            detections = self.detector.detect_image(
                frame, 
                filter_vehicles_only=True,
                min_aspect_ratio=0.5,
                max_aspect_ratio=4.0,
                horizon_y_ratio=0.1
            )

            # Use ByteTrack for advanced tracking
            if self.use_bytetrack:
                # Filter for vehicles and update ByteTrack
                vehicle_detections = []
                for det in detections:
                    class_id = det.get('class_id', -1)
                    if class_id in self.vehicle_class_ids:
                        vehicle_detections.append(det)

                # Update ByteTrack
                bytetrack_results = self.bytetracker.update(vehicle_detections, self.frame_count)

                # Convert to standard format
                det_boxes = []
                det_confs = []
                track_ids = []

                for track in bytetrack_results:
                    bbox = track.bbox
                    det_boxes.append([bbox[0], bbox[1], bbox[2], bbox[3]])
                    det_confs.append(track.confidence)
                    track_ids.append(track.track_id)
            else:
                # Simple IoU matching
                det_boxes = []
                det_confs = []
                for det in detections:
                    # Filter: only keep vehicle classes
                    class_id = det.get('class_id', -1)
                    if class_id not in self.vehicle_class_ids:
                        continue

                    x, y, w, h = det['box']
                    det_boxes.append([x, y, x + w, y + h])
                    det_confs.append(det['confidence'])
        else:
            # YOLOv8 with built-in tracking
            results = self.model.track(
                frame,
                persist=True,
                conf=self.conf_threshold,
                iou=self.nms_threshold,
                tracker='bytetrack.yaml',
                verbose=False
            )

            det_boxes = []
            det_confs = []
            track_ids = []

            if results[0].boxes is not None:
                if results[0].boxes.id is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    confs = results[0].boxes.conf.cpu().numpy()
                    ids = results[0].boxes.id.cpu().numpy().astype(int)
                    classes = results[0].boxes.cls.cpu().numpy().astype(int)

                    # Filter for vehicle classes only (COCO pretrained models)
                    for i, (box, conf, track_id, cls_id) in enumerate(zip(boxes, confs, ids, classes)):
                        if cls_id in self.vehicle_class_ids:
                            det_boxes.append(box.tolist())
                            det_confs.append(float(conf))
                            track_ids.append(int(track_id))

        # For NCNN without ByteTrack, use centroid or simple IoU matching
        if self.use_ncnn and not self.use_bytetrack:
            if self.use_centroid:
                track_ids = self._match_detections_centroid(det_boxes)
            else:
                track_ids = self._match_detections_to_tracks(det_boxes, det_confs)

        # Update tracked cars
        current_track_ids = set()
        tracked_cars_list = []

        for bbox, conf, track_id in zip(det_boxes, det_confs, track_ids):
            bbox = tuple(map(int, bbox))

            # Estimate distance
            distance = self._estimate_distance(bbox, lidar_data, frame_width)

            # Update or create track
            if track_id in self.tracked_cars:
                car = self.tracked_cars[track_id]
                car.bbox = bbox
                car.confidence = conf
                car.distance = distance
                car.time_since_update = 0
                car.lost = False
                car.age += 1
            else:
                car = TrackedCar(
                    track_id=track_id,
                    bbox=bbox,
                    confidence=conf,
                    distance=distance,
                    age=1
                )
                self.tracked_cars[track_id] = car

            # Update history and estimate speed
            car.update_history(timestamp, bbox, distance)
            car.speed = car.estimate_speed()
            car.position = car.get_position(frame_width)

            current_track_ids.add(track_id)
            tracked_cars_list.append(car)

        # Update lost tracks
        for track_id, car in list(self.tracked_cars.items()):
            if track_id not in current_track_ids:
                car.time_since_update += 1
                car.lost = True

                # Remove old lost tracks
                if car.time_since_update > self.track_buffer:
                    del self.tracked_cars[track_id]

        return tracked_cars_list

    def _match_detections_to_tracks(self,
                                    det_boxes: List,
                                    det_confs: List) -> List[int]:
        """
        Simple IoU-based tracking for NCNN (fallback when no ByteTrack)

        Returns: List of track IDs for each detection
        """
        track_ids = []

        for det_bbox in det_boxes:
            best_iou = 0.0
            best_track_id = None

            # Find best matching existing track
            for track_id, car in self.tracked_cars.items():
                if car.lost:
                    continue
                iou = self._compute_iou(det_bbox, car.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_track_id = track_id

            # Assign track ID
            if best_iou > 0.3:  # IoU threshold
                track_ids.append(best_track_id)
            else:
                # New track
                track_ids.append(self.next_track_id)
                self.next_track_id += 1

        return track_ids

    def _compute_iou(self, bbox1: Tuple, bbox2: Tuple) -> float:
        """Compute IoU between two bboxes"""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2

        # Intersection
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)

        inter_area = max(0, xi_max - xi_min) * max(0, yi_max - yi_min)

        # Union
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area

        if union_area == 0:
            return 0.0

        return inter_area / union_area

    def _match_detections_centroid(self, det_boxes: List) -> List[int]:
        """
        Centroid-based tracking: assigns each detection to the nearest active
        track by Euclidean distance between bounding-box centres.

        Avoids all area/intersection computations, making it slightly cheaper
        than IoU matching when the car count is very low (≤ 3).  Trade-off:
        less robust when two cars overlap in the frame.

        Args:
            det_boxes: List of [x1, y1, x2, y2] bounding boxes

        Returns:
            List of track IDs (one per detection)
        """
        track_ids = []
        assigned_track_ids: set = set()

        for det_bbox in det_boxes:
            det_cx = (det_bbox[0] + det_bbox[2]) / 2.0
            det_cy = (det_bbox[1] + det_bbox[3]) / 2.0

            best_dist = float(self.centroid_max_dist)
            best_track_id = None

            for track_id, car in self.tracked_cars.items():
                if car.lost or track_id in assigned_track_ids:
                    continue
                cx = (car.bbox[0] + car.bbox[2]) / 2.0
                cy = (car.bbox[1] + car.bbox[3]) / 2.0
                dist = ((det_cx - cx) ** 2 + (det_cy - cy) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_track_id = track_id

            if best_track_id is not None:
                track_ids.append(best_track_id)
                assigned_track_ids.add(best_track_id)
            else:
                # New track
                track_ids.append(self.next_track_id)
                self.next_track_id += 1

        return track_ids

    def _estimate_distance(self,
                          bbox: Tuple[int, int, int, int],
                          lidar_data: Optional[np.ndarray],
                          frame_width: int) -> Optional[float]:
        """
        Estimate distance to car using LiDAR fusion or visual estimation

        Args:
            bbox: Bounding box (x1, y1, x2, y2)
            lidar_data: LiDAR distance array (360 degrees, in mm)
            frame_width: Frame width in pixels

        Returns:
            Distance in meters
        """
        # Method 1: LiDAR fusion (preferred)
        if lidar_data is not None:
            lidar_distance = self._get_lidar_distance_at_bbox(bbox, lidar_data, frame_width)
            if lidar_distance is not None:
                return lidar_distance

        # Method 2: Visual estimation from bbox height
        bbox_height = bbox[3] - bbox[1]
        if bbox_height > 0:
            # Calibration: distance = K / height
            # For 1/10 scale car: ~110mm tall, at 1m distance ≈ X pixels
            # Tune K based on your camera and resolution
            distance = self.BBOX_HEIGHT_TO_DISTANCE_K / bbox_height
            return max(0.2, min(distance, 10.0))  # Clamp to reasonable range

        return None

    def _get_lidar_distance_at_bbox(self,
                                    bbox: Tuple[int, int, int, int],
                                    lidar_data: np.ndarray,
                                    frame_width: int) -> Optional[float]:
        """
        Get LiDAR distance at bbox center using camera-LiDAR fusion

        Args:
            bbox: Bounding box
            lidar_data: 360-element array with distances in mm
            frame_width: Frame width

        Returns:
            Distance in meters
        """
        # Calculate bbox center
        bbox_center_x = (bbox[0] + bbox[2]) / 2

        # Map pixel position to LiDAR angle
        # Camera FOV spans lidar_data angles
        # Assuming camera is centered and aligned with LiDAR forward (90°)

        # Normalize to [-0.5, 0.5]
        normalized_x = (bbox_center_x / frame_width) - 0.5

        # Map to angle offset
        angle_offset = normalized_x * self.camera_fov

        # LiDAR forward is 90° (typical setup)
        # With -89° heading offset from your config
        lidar_center_angle = 90
        lidar_angle = int(lidar_center_angle + angle_offset) % 360

        # Sample LiDAR with tolerance
        tolerance = 10  # degrees
        distances = []

        for offset in range(-tolerance, tolerance + 1):
            idx = (lidar_angle + offset) % 360
            if lidar_data[idx] > 0:  # Valid reading
                distances.append(lidar_data[idx])

        if distances:
            median_distance_mm = np.median(distances)
            return median_distance_mm / 1000.0  # Convert to meters

        return None

    def get_closest_car(self) -> Optional[TrackedCar]:
        """Get the closest tracked car"""
        active_cars = [car for car in self.tracked_cars.values()
                      if not car.lost and car.distance is not None]

        if not active_cars:
            return None

        return min(active_cars, key=lambda c: c.distance)

    def get_cars_in_position(self, position: str) -> List[TrackedCar]:
        """Get all cars in a specific position (left/center/right)"""
        return [car for car in self.tracked_cars.values()
                if not car.lost and car.position == position]

    def draw_tracking(self, frame: np.ndarray,
                     tracked_cars: List[TrackedCar]) -> np.ndarray:
        """
        Draw tracking visualization on frame

        Args:
            frame: Input frame
            tracked_cars: List of tracked cars

        Returns:
            Frame with visualization
        """
        result = frame.copy()

        for car in tracked_cars:
            if car.lost:
                continue

            x1, y1, x2, y2 = car.bbox

            # Generate unique color for each car based on track_id
            color = (
                int((car.track_id * 73) % 255),
                int((car.track_id * 149) % 255),
                int((car.track_id * 211) % 255)
            )

            # Draw bbox
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

            # Draw track ID
            cv2.putText(result, f"car ID:{car.track_id}",
            (x1, y1 - 50),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw confidence
            cv2.putText(result, f"conf: {car.confidence:.2f}",
                       (x1, y1 - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Draw distance
            if car.distance is not None:
                dist_text = f"{car.distance:.2f}m"
                cv2.putText(result, dist_text,
                           (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Draw speed
            if car.speed is not None:
                speed_text = f"{car.speed:.2f}m/s"
                if car.speed > 0:
                    speed_text += " ↑"  # Approaching
                else:
                    speed_text += " ↓"  # Moving away
                cv2.putText(result, speed_text,
                           (x1, y2 + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Draw summary
        active_count = sum(1 for c in tracked_cars if not c.lost)
        cv2.putText(result, f"Tracked: {active_count}",
                   (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return result


if __name__ == "__main__":
    """Test the car tracker with a video or images"""
    import sys

    # Test with NCNN model
    tracker = CarTracker(
        model_path="nn/yolov8n_ncnn_model",
        use_ncnn=True,
        camera_fov=120.0
    )

    print("Car Tracker initialized successfully!")
    print(f"Camera FOV: {tracker.camera_fov}°")
    print(f"Confidence threshold: {tracker.conf_threshold}")
    print(f"Backend: {'NCNN' if tracker.use_ncnn else 'PyTorch'}")

    # Test with a sample image
    test_image = "photos/18.jpg"
    if len(sys.argv) > 1:
        test_image = sys.argv[1]

    import os
    if os.path.exists(test_image):
        from vision_utils import load_image
        img = load_image(test_image)
        img = cv2.resize(img, (640, 360))

        # Simulate LiDAR data (replace with real LiDAR in production)
        lidar_data = np.random.randint(500, 3000, 360)  # Mock data in mm

        tracked_cars = tracker.detect_and_track(img, lidar_data)

        print(f"\nDetected {len(tracked_cars)} cars:")
        for car in tracked_cars:
            if car.distance and car.speed:
                print(f"  ID {car.track_id}: confidence={car.confidence:.2f}, {car.position}, "
                      f"dist={car.distance:.2f}m, speed={car.speed:.2f}m/s")
            else:
                print(f"  ID {car.track_id}: confidence={car.confidence:.2f}")

        # Draw and show
        result = tracker.draw_tracking(img, tracked_cars)
        cv2.imwrite("tracker_test_result.jpg", result)
        print(f"\nResult saved to tracker_test_result.jpg")