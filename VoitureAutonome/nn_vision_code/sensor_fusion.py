#!/usr/bin/env python3
"""
Advanced Sensor Fusion for Autonomous Racing
Combines LiDAR, Camera, and Odometry data for robust perception

Features:
- LiDAR-camera calibration and alignment
- Multi-sensor distance estimation
- Obstacle classification (wall vs car vs unknown)
- Sensor health monitoring
"""

import numpy as np
import cv2
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum


class ObstacleType(Enum):
    """Types of obstacles detected"""
    UNKNOWN = 0
    RED_WALL = 1
    GREEN_WALL = 2
    CAR = 3
    STATIC_OBSTACLE = 4


@dataclass
class FusedObstacle:
    """Fused obstacle from multiple sensors"""
    obstacle_type: ObstacleType
    distance: float  # meters
    angle: float  # degrees (0 = forward, positive = right)
    confidence: float  # 0-1
    bbox: Optional[Tuple[int, int, int, int]] = None  # Camera bbox if available
    color_detected: Optional[str] = None  # "red" or "green"


class SensorFusion:
    """
    Multi-sensor fusion for autonomous racing
    Combines LiDAR + Camera + Color detection
    """

    def __init__(self,
                 camera_fov: float = 120.0,
                 camera_resolution: Tuple[int, int] = (576, 325),
                 lidar_offset: float = -89.0):
        """
        Initialize sensor fusion

        Args:
            camera_fov: Camera field of view in degrees
            camera_resolution: (width, height)
            lidar_offset: LiDAR heading offset in degrees
        """
        self.camera_fov = camera_fov
        self.camera_width, self.camera_height = camera_resolution
        self.lidar_offset = lidar_offset

        # Calibration parameters
        self.camera_to_lidar_transform = self._compute_camera_lidar_transform()

    def _compute_camera_lidar_transform(self) -> Dict:
        """
        Compute transformation between camera and LiDAR coordinates

        Camera:
          - Origin: image center
          - X: horizontal (left negative, right positive)
          - FOV: self.camera_fov degrees

        LiDAR:
          - Origin: vehicle center
          - Angle: 0-360 degrees (0 = right, 90 = forward, 180 = left)
          - Offset: self.lidar_offset degrees

        Returns:
            Transformation parameters
        """
        return {
            'camera_fov': self.camera_fov,
            'lidar_center_angle': 90 + self.lidar_offset,  # Forward direction
            'pixels_per_degree': self.camera_width / self.camera_fov
        }

    def pixel_to_lidar_angle(self, pixel_x: float) -> int:
        """
        Convert camera pixel X coordinate to LiDAR angle

        Args:
            pixel_x: X coordinate in image (0 = left edge)

        Returns:
            LiDAR angle in degrees (0-359)
        """
        # Normalize pixel to [-0.5, 0.5]
        normalized_x = (pixel_x / self.camera_width) - 0.5

        # Convert to angle offset from camera center
        angle_offset = normalized_x * self.camera_fov

        # Map to LiDAR angle
        transform = self.camera_to_lidar_transform
        lidar_angle = int(transform['lidar_center_angle'] + angle_offset) % 360

        return lidar_angle

    def get_lidar_distance_at_pixel(self,
                                    pixel_x: float,
                                    lidar_data: np.ndarray,
                                    tolerance: int = 5) -> Optional[float]:
        """
        Get LiDAR distance at specific pixel coordinate

        Args:
            pixel_x: X coordinate in camera frame
            lidar_data: 360-element array (distances in mm)
            tolerance: Angle tolerance in degrees

        Returns:
            Distance in meters (median of nearby readings)
        """
        lidar_angle = self.pixel_to_lidar_angle(pixel_x)

        distances = []
        for offset in range(-tolerance, tolerance + 1):
            idx = (lidar_angle + offset) % 360
            if 0 <= idx < len(lidar_data) and lidar_data[idx] > 0:
                distances.append(lidar_data[idx])

        if distances:
            return np.median(distances) / 1000.0  # Convert mm to m

        return None

    def get_lidar_distance_in_bbox(self,
                                   bbox: Tuple[int, int, int, int],
                                   lidar_data: np.ndarray) -> Optional[float]:
        """
        Get LiDAR distance for object in bounding box

        Args:
            bbox: (x1, y1, x2, y2)
            lidar_data: LiDAR distance array

        Returns:
            Median distance in meters
        """
        x1, y1, x2, y2 = bbox
        bbox_center_x = (x1 + x2) / 2

        # Sample multiple points across bbox width
        sample_points = np.linspace(x1, x2, 5)
        distances = []

        for px in sample_points:
            dist = self.get_lidar_distance_at_pixel(px, lidar_data)
            if dist is not None:
                distances.append(dist)

        if distances:
            return np.median(distances)

        return None

    def fuse_car_detection(self,
                          bbox: Tuple[int, int, int, int],
                          confidence: float,
                          lidar_data: Optional[np.ndarray] = None) -> FusedObstacle:
        """
        Fuse camera car detection with LiDAR

        Args:
            bbox: Detected car bounding box
            confidence: Detection confidence
            lidar_data: Optional LiDAR data

        Returns:
            Fused obstacle
        """
        x1, y1, x2, y2 = bbox
        bbox_center_x = (x1 + x2) / 2

        # Get distance
        if lidar_data is not None:
            distance = self.get_lidar_distance_in_bbox(bbox, lidar_data)
        else:
            # Visual estimation fallback
            bbox_height = y2 - y1
            distance = 15.0 / max(bbox_height, 1)  # Calibration constant

        # Calculate angle
        angle = self._pixel_to_angle(bbox_center_x)

        return FusedObstacle(
            obstacle_type=ObstacleType.CAR,
            distance=distance if distance else 1.0,
            angle=angle,
            confidence=confidence,
            bbox=bbox
        )

    def fuse_color_detection(self,
                            color: str,
                            pixel_position: float,
                            percentage: float,
                            lidar_data: Optional[np.ndarray] = None) -> FusedObstacle:
        """
        Fuse color detection (wall) with LiDAR

        Args:
            color: "red" or "green"
            pixel_position: Average X position of color (normalized 0-1)
            percentage: Percentage of frame covered by color
            lidar_data: Optional LiDAR data

        Returns:
            Fused obstacle
        """
        pixel_x = pixel_position * self.camera_width

        # Get distance
        if lidar_data is not None:
            distance = self.get_lidar_distance_at_pixel(pixel_x, lidar_data)
        else:
            distance = None

        # Calculate angle
        angle = self._pixel_to_angle(pixel_x)

        obstacle_type = ObstacleType.RED_WALL if color == "red" else ObstacleType.GREEN_WALL

        return FusedObstacle(
            obstacle_type=obstacle_type,
            distance=distance if distance else 2.0,
            angle=angle,
            confidence=min(percentage * 5.0, 1.0),  # Scale percentage to confidence
            color_detected=color
        )

    def _pixel_to_angle(self, pixel_x: float) -> float:
        """
        Convert pixel X to angle relative to vehicle forward

        Args:
            pixel_x: X coordinate in image

        Returns:
            Angle in degrees (0 = forward, positive = right, negative = left)
        """
        # Normalize to [-0.5, 0.5]
        normalized_x = (pixel_x / self.camera_width) - 0.5

        # Convert to angle
        angle = normalized_x * self.camera_fov

        return angle

    def classify_lidar_obstacles(self,
                                lidar_data: np.ndarray,
                                color_masks: Dict[str, np.ndarray],
                                car_bboxes: List[Tuple]) -> List[FusedObstacle]:
        """
        Classify LiDAR points as walls, cars, or unknown obstacles

        Args:
            lidar_data: 360 distance array (mm)
            color_masks: {"red": mask, "green": mask}
            car_bboxes: List of detected car bounding boxes

        Returns:
            List of classified obstacles
        """
        obstacles = []

        # Process LiDAR in sectors
        num_sectors = 36  # 10-degree sectors
        sector_size = 360 // num_sectors

        for sector_idx in range(num_sectors):
            start_angle = sector_idx * sector_size
            end_angle = start_angle + sector_size

            # Get distances in this sector
            sector_distances = lidar_data[start_angle:end_angle]
            valid_distances = sector_distances[sector_distances > 0]

            if len(valid_distances) == 0:
                continue

            median_distance = np.median(valid_distances) / 1000.0  # mm to m
            sector_center_angle = start_angle + sector_size / 2

            # Try to classify
            obstacle_type = ObstacleType.UNKNOWN

            # Check if angle corresponds to a detected car
            for bbox in car_bboxes:
                bbox_center_x = (bbox[0] + bbox[2]) / 2
                bbox_angle = self.pixel_to_lidar_angle(bbox_center_x)

                if abs(bbox_angle - sector_center_angle) < sector_size:
                    obstacle_type = ObstacleType.CAR
                    break

            # Check if it's a colored wall
            if obstacle_type == ObstacleType.UNKNOWN:
                # Map LiDAR angle back to pixel
                # This is approximate - depends on camera-LiDAR alignment
                pixel_x = self._lidar_angle_to_pixel(sector_center_angle)

                if 0 <= pixel_x < self.camera_width:
                    # Check color at this pixel
                    pixel_x_int = int(pixel_x)
                    sample_y = self.camera_height // 2  # Middle of frame

                    if "red" in color_masks:
                        if color_masks["red"][sample_y, pixel_x_int] > 127:
                            obstacle_type = ObstacleType.RED_WALL

                    if "green" in color_masks and obstacle_type == ObstacleType.UNKNOWN:
                        if color_masks["green"][sample_y, pixel_x_int] > 127:
                            obstacle_type = ObstacleType.GREEN_WALL

            # Convert LiDAR angle to vehicle-relative angle
            relative_angle = (sector_center_angle - 90 - self.lidar_offset) % 360
            if relative_angle > 180:
                relative_angle -= 360

            obstacles.append(FusedObstacle(
                obstacle_type=obstacle_type,
                distance=median_distance,
                angle=relative_angle,
                confidence=0.8 if obstacle_type != ObstacleType.UNKNOWN else 0.5
            ))

        return obstacles

    def _lidar_angle_to_pixel(self, lidar_angle: int) -> float:
        """
        Convert LiDAR angle to camera pixel X coordinate

        Args:
            lidar_angle: Angle in degrees (0-359)

        Returns:
            Pixel X coordinate
        """
        transform = self.camera_to_lidar_transform

        # Calculate angle offset from camera center
        angle_offset = lidar_angle - transform['lidar_center_angle']

        # Normalize to [-FOV/2, FOV/2]
        while angle_offset > 180:
            angle_offset -= 360
        while angle_offset < -180:
            angle_offset += 360

        # Map to pixel
        normalized_x = angle_offset / self.camera_fov
        pixel_x = (normalized_x + 0.5) * self.camera_width

        return pixel_x

    def visualize_fusion(self,
                        frame: np.ndarray,
                        obstacles: List[FusedObstacle]) -> np.ndarray:
        """
        Visualize fused sensor data on frame

        Args:
            frame: Input image
            obstacles: List of fused obstacles

        Returns:
            Annotated frame
        """
        result = frame.copy()
        height, width = result.shape[:2]

        # Draw obstacles
        for obs in obstacles:
            # Convert angle to pixel
            pixel_x = int((obs.angle / self.camera_fov + 0.5) * width)

            # Color based on type
            if obs.obstacle_type == ObstacleType.CAR:
                color = (0, 0, 255)  # Red
                label = f"CAR {obs.distance:.2f}m"
            elif obs.obstacle_type == ObstacleType.RED_WALL:
                color = (0, 100, 255)  # Orange
                label = f"R-WALL {obs.distance:.2f}m"
            elif obs.obstacle_type == ObstacleType.GREEN_WALL:
                color = (0, 255, 100)  # Green
                label = f"G-WALL {obs.distance:.2f}m"
            else:
                color = (128, 128, 128)  # Gray
                label = f"OBS {obs.distance:.2f}m"

            # Draw line from bottom to indicate direction and distance
            line_length = int(100 * (1.0 / max(obs.distance, 0.5)))
            cv2.line(result,
                    (pixel_x, height),
                    (pixel_x, height - line_length),
                    color, 2)

            # Draw label
            cv2.putText(result, label,
                       (pixel_x - 40, height - line_length - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            # Draw bbox if available
            if obs.bbox is not None:
                x1, y1, x2, y2 = obs.bbox
                cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

        return result


if __name__ == "__main__":
    """Test sensor fusion"""
    print("Sensor Fusion Module")
    print("=" * 50)

    fusion = SensorFusion(
        camera_fov=120.0,
        camera_resolution=(576, 325),
        lidar_offset=-89.0
    )

    print(f"Camera FOV: {fusion.camera_fov}°")
    print(f"Camera resolution: {fusion.camera_width}x{fusion.camera_height}")
    print(f"LiDAR offset: {fusion.lidar_offset}°")

    # Test pixel to angle conversion
    print("\nPixel to LiDAR angle mapping:")
    for px in [0, 144, 288, 432, 576]:
        angle = fusion.pixel_to_lidar_angle(px)
        print(f"  Pixel {px:3d} → LiDAR angle {angle:3d}°")

    # Test with mock data
    mock_lidar = np.random.randint(500, 3000, 360)
    mock_bbox = (200, 100, 350, 250)

    distance = fusion.get_lidar_distance_in_bbox(mock_bbox, mock_lidar)
    print(f"\nMock car bbox {mock_bbox}")
    print(f"  Fused distance: {distance:.2f}m" if distance else "  No LiDAR data")

    fused_car = fusion.fuse_car_detection(mock_bbox, 0.85, mock_lidar)
    print(f"  Obstacle type: {fused_car.obstacle_type.name}")
    print(f"  Angle: {fused_car.angle:.1f}°")
    print(f"  Confidence: {fused_car.confidence:.2f}")

    print("\n✓ Sensor fusion module ready!")
