#!/usr/bin/env python3
"""
ByteTrack implementation for NCNN
Provides advanced multi-object tracking with motion prediction
Works seamlessly with YOLOv8 NCNN detector

Reference: https://github.com/FoundationVision/ByteTrack
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import deque
import time


@dataclass
class STrack:
    """Single track object with state and motion prediction"""
    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    frame_id: int
    state: str = "tracked"  # "tracked", "lost", "removed"

    # Motion model
    position: np.ndarray = field(default_factory=lambda: np.zeros(2))  # [cx, cy]
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))  # [vx, vy]

    # Track history
    history: deque = field(default_factory=lambda: deque(maxlen=30))
    time_since_update: int = 0
    age: int = 0

    def update(self, bbox: np.ndarray, confidence: float, frame_id: int):
        """Update track with new detection"""
        new_center = np.array([
            (bbox[0] + bbox[2]) / 2,
            (bbox[1] + bbox[3]) / 2
        ])

        # Update velocity (simple motion model)
        if len(self.history) > 0:
            last_center = self.history[-1]['center']
            self.velocity = new_center - last_center

        # Update position
        self.position = new_center

        # Add to history
        self.history.append({
            'bbox': bbox,
            'center': new_center,
            'confidence': confidence,
            'frame_id': frame_id,
            'timestamp': time.time()
        })

        self.bbox = bbox
        self.confidence = confidence
        self.frame_id = frame_id
        self.time_since_update = 0
        self.age += 1
        self.state = "tracked"

    def predict(self) -> np.ndarray:
        """Predict next bbox position using velocity"""
        mean_pos = self.position.copy()

        # Simple linear motion prediction
        mean_pos += self.velocity

        # Predict bbox (assuming constant size)
        bbox = self.bbox.copy()
        hw = (bbox[2] - bbox[0]) / 2
        hh = (bbox[3] - bbox[1]) / 2

        pred_bbox = np.array([
            mean_pos[0] - hw,
            mean_pos[1] - hh,
            mean_pos[0] + hw,
            mean_pos[1] + hh
        ])

        return pred_bbox

    def mark_lost(self):
        """Mark track as lost"""
        self.state = "lost"

    def mark_removed(self):
        """Mark track as removed"""
        self.state = "removed"


class ByteTrackNCNN:
    """
    ByteTrack implementation for NCNN detections

    Key features:
    - Two-stage association (high-confidence + low-confidence)
    - Motion prediction with Kalman-like velocity tracking
    - Better handling of occlusions and close objects
    - Suitable for racing scenarios with multiple cars
    """

    def __init__(self,
                 track_buffer: int = 30,
                 high_conf_threshold: float = 0.5,
                 low_conf_threshold: float = 0.1,
                 iou_threshold: float = 0.3):
        """
        Initialize ByteTrack

        Args:
            track_buffer: Frames to keep lost tracks before removing
            high_conf_threshold: High confidence threshold for first association
            low_conf_threshold: Low confidence threshold for second association
            iou_threshold: IoU threshold for matching
        """
        self.track_buffer = track_buffer
        self.high_conf_threshold = high_conf_threshold
        self.low_conf_threshold = low_conf_threshold
        self.iou_threshold = iou_threshold

        self.tracked_tracks: Dict[int, STrack] = {}
        self.lost_tracks: Dict[int, STrack] = {}
        self.removed_tracks: Dict[int, STrack] = {}

        self.frame_id = 0
        self.next_track_id = 1

    def update(self, detections: List[Dict], frame_id: Optional[int] = None) -> List[STrack]:
        """
        Update tracks with new detections

        Args:
            detections: List of detections from NCNN detector
                       Format: [{'box': (x, y, w, h), 'confidence': float, ...}]
            frame_id: Optional frame ID (auto-incremented if not provided)

        Returns:
            List of tracked objects
        """
        if frame_id is None:
            self.frame_id += 1
        else:
            self.frame_id = frame_id

        # Convert detections to bboxes [x1, y1, x2, y2]
        bboxes = []
        confidences = []

        for det in detections:
            x, y, w, h = det['box']
            bbox = np.array([x, y, x + w, y + h], dtype=np.float32)
            bboxes.append(bbox)
            confidences.append(det['confidence'])

        if len(bboxes) == 0:
            bboxes = np.empty((0, 4))
            confidences = np.array([])
        else:
            bboxes = np.array(bboxes)
            confidences = np.array(confidences)

        # Split detections into high and low confidence
        high_conf_mask = confidences >= self.high_conf_threshold
        low_conf_mask = (confidences >= self.low_conf_threshold) & (confidences < self.high_conf_threshold)

        high_bboxes = bboxes[high_conf_mask]
        high_confs = confidences[high_conf_mask]
        low_bboxes = bboxes[low_conf_mask]
        low_confs = confidences[low_conf_mask]

        # Predict positions for tracked tracks
        for track_id, track in list(self.tracked_tracks.items()):
            track.predict()

        # First association: High-confidence detections with tracked tracks
        matched_indices, unmatched_tracked, unmatched_high = self._match_detections(
            high_bboxes, self.tracked_tracks
        )

        # Update matched tracks
        for det_idx, track_id in matched_indices:
            self.tracked_tracks[track_id].update(
                high_bboxes[det_idx],
                high_confs[det_idx],
                self.frame_id
            )

        # Second association: Low-confidence detections with unmatched tracked tracks
        # Filter unmatched to only those still in tracked_tracks
        unmatched_tracked_dict = {}
        for track_id in unmatched_tracked:
            if track_id in self.tracked_tracks:
                unmatched_tracked_dict[track_id] = self.tracked_tracks[track_id]

        low_matched, _, _ = self._match_detections(
            low_bboxes,
            unmatched_tracked_dict
        )

        for det_idx, track_id in low_matched:
            self.tracked_tracks[track_id].update(
                low_bboxes[det_idx],
                low_confs[det_idx],
                self.frame_id
            )

        # Unmatched high-confidence detections become new tracks
        matched_high_det_indices = [m[0] for m in matched_indices]
        for det_idx in range(len(high_bboxes)):
            if det_idx not in matched_high_det_indices:
                self._create_track(high_bboxes[det_idx], high_confs[det_idx])

        # Update lost tracks
        for track_id in unmatched_tracked:
            if track_id in self.tracked_tracks:
                track = self.tracked_tracks[track_id]
                track.time_since_update += 1
                track.mark_lost()

                if track.time_since_update > self.track_buffer:
                    self.removed_tracks[track_id] = self.tracked_tracks.pop(track_id)
                else:
                    self.lost_tracks[track_id] = self.tracked_tracks.pop(track_id)

        # Return active tracked objects
        return list(self.tracked_tracks.values())

    def _match_detections(self,
                         bboxes: np.ndarray,
                         tracks: Dict[int, STrack]) -> Tuple[List, List, List]:
        """
        Match detections to tracks using IoU

        Returns:
            (matched_pairs, unmatched_detections, unmatched_track_ids)
        """
        if len(tracks) == 0:
            return [], list(range(len(bboxes))), []

        if len(bboxes) == 0:
            return [], [], list(tracks.keys())

        # Compute IoU matrix
        track_ids = list(tracks.keys())
        iou_matrix = np.zeros((len(bboxes), len(tracks)))

        for i, bbox in enumerate(bboxes):
            for j, track_id in enumerate(track_ids):
                track = tracks[track_id]
                iou = self._compute_iou(bbox, track.bbox)
                iou_matrix[i, j] = iou

        # Greedy matching: assign highest IoU pairs
        matched_pairs = []
        unmatched_dets = set(range(len(bboxes)))
        unmatched_track_indices = set(range(len(tracks)))

        while True:
            if len(unmatched_dets) == 0 or len(unmatched_track_indices) == 0:
                break

            # Find best match among unmatched
            best_iou = self.iou_threshold - 1e-6
            best_i, best_j = -1, -1

            for i in unmatched_dets:
                for j in unmatched_track_indices:
                    if iou_matrix[i, j] > best_iou:
                        best_iou = iou_matrix[i, j]
                        best_i, best_j = i, j

            if best_i == -1:
                break

            # Record match
            matched_pairs.append((best_i, track_ids[best_j]))
            unmatched_dets.discard(best_i)
            unmatched_track_indices.discard(best_j)

        # Convert track indices to IDs
        unmatched_track_ids = [track_ids[j] for j in unmatched_track_indices]

        return matched_pairs, list(unmatched_dets), unmatched_track_ids

    def _compute_iou(self, bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        """Compute IoU between two bboxes [x1, y1, x2, y2]"""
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

    def _create_track(self, bbox: np.ndarray, confidence: float):
        """Create a new track"""
        track = STrack(
            track_id=self.next_track_id,
            bbox=bbox,
            confidence=confidence,
            frame_id=self.frame_id
        )
        track.position = np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])
        track.history.append({
            'bbox': bbox,
            'center': track.position,
            'confidence': confidence,
            'frame_id': self.frame_id,
            'timestamp': time.time()
        })

        self.tracked_tracks[self.next_track_id] = track
        self.next_track_id += 1

    def get_tracked_objects(self) -> List[STrack]:
        """Get all currently tracked objects"""
        return list(self.tracked_tracks.values())

    def reset(self):
        """Reset tracker state"""
        self.tracked_tracks.clear()
        self.lost_tracks.clear()
        self.removed_tracks.clear()
        self.frame_id = 0
        self.next_track_id = 1


if __name__ == "__main__":
    """Test ByteTrack with mock NCNN detections"""
    import cv2
    from test_yolov8_ncnn import YoloV8NCNNDetector

    # Initialize tracker
    tracker = ByteTrackNCNN(
        track_buffer=30,
        high_conf_threshold=0.5,
        low_conf_threshold=0.1,
        iou_threshold=0.3
    )

    # Test with image
    img = cv2.imread("photos/18.jpg")
    if img is not None:
        img = cv2.flip(img, 0)
        img = cv2.resize(img, (640, 360))

        # Load detector
        detector = YoloV8NCNNDetector(
            "nn/yolov8n_ncnn_model/model.ncnn.param",
            "nn/yolov8n_ncnn_model/model.ncnn.bin"
        )
        detector.set_conf_threshold(0.1)  # Lower threshold for ByteTrack

        # Run detection
        detections = detector.detect_image(img)

        # Update tracker
        tracked = tracker.update(detections)

        print(f"Detections: {len(detections)}")
        print(f"Tracked: {len(tracked)}")

        for track in tracked:
            print(f"  ID {track.track_id}: conf={track.confidence:.2f}, "
                  f"age={track.age}, pos={track.position}")
    else:
        print("Image not found")
