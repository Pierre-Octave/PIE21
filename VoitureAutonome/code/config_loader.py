"""
Centralized Configuration Loader System
Handles all configuration parameters with validation and type safety
"""

import json
import os
from typing import Any, Dict, Optional, TypeVar, Generic
from dataclasses import dataclass, field, asdict
from enum import Enum
import logging
import numpy as np

logger = logging.getLogger(__name__)

T = TypeVar('T')


class ConfigCategory(Enum):
    """Configuration categories for organization"""
    GENERAL = "GENERAL"
    LIDAR = "LIDAR"
    CAMERA = "CAMERA"
    STEERING = "STEERING"
    MOTOR = "MOTOR"
    NAVIGATION = "NAVIGATION"
    SAFETY = "SAFETY"
    VISUALIZATION = "VISUALIZATION"
    VISION = "VISION"


@dataclass
class GeneralConfig:
    """General car configuration"""
    car_name: str = "Voiture-Couleur"
    enable_logging: bool = True
    log_level: str = "INFO"
    enable_visualization: bool = False
    

@dataclass
class LidarConfig:
    """LiDAR sensor configuration"""
    baudrate: int = 256000
    heading_offset_deg: int = -89
    point_timeout_ms: int = 1000
    fov_filter: int = 180
    field_of_view_deg: int = 180
    convolution_size: int = 71
    lecture_max_distance: float = 5.0
    port: str = "/dev/ttyUSB0"

@dataclass
class SerialConfig:
    """Arduino/SENSORS serial configuration"""
    port: str = "/dev/ttyACM0"
    baudrate: int = 115200
    

@dataclass
class CameraConfig:
    """Camera configuration"""
    left_wall_color: str = "GREEN"
    right_wall_color: str = "RED"
    TRACK_DIRECTION: int = 0
    width: int = 160
    height: int = 120
    rotation: int = 180  # degrees
    offcenter: float = 0.2
    min_detection_ratio: float = 12.0
    reverse_color_threshold: float = 0.10
    
    red_brighter_hsv_lower: list = field(default_factory=lambda: [0, 100, 100])
    red_brighter_hsv_upper: list = field(default_factory=lambda: [10, 255, 255])
    red_darker_hsv_lower: list = field(default_factory=lambda: [160, 100, 100])
    red_darker_hsv_upper: list = field(default_factory=lambda: [180, 255, 255])
    green_hsv_lower: list = field(default_factory=lambda: [30, 50, 50])
    green_hsv_upper: list = field(default_factory=lambda: [80, 255, 255])
    
    

@dataclass
class SteeringConfig:
    """Steering control configuration"""
    limit: float = 18.0
    dc_min: float = 5.0
    dc_max: float = 8.6
    channel: int = 1
    frequency: float = 50.0
     
    # getters: 
    @property
    def variation_rate(self) -> float:
        return 0.5 * (self.dc_max - self.dc_min) / self.limit
    @property
    def center(self) -> float:
        return 0.5 * (self.dc_max + self.dc_min)
        
    @property
    def steer_factor(self) -> np.ndarray:
        factor = np.array([
            [0.00, 0.000],
            [10.0, 0.167],
            [20.0, 0.360],
            [30.0, 0.680],
            [40.0, 0.900],
            [50.0, 1.000]
        ])
        factor[:, 1] *= self.limit
        return factor


@dataclass
class MotorConfig:
    """Motor/ESC configuration"""
    dc_min: float = 5.0
    dc_max: float = 10.0
    channel: int = 0
    frequency: float = 50.0
    neutral_dc: float = 7.5
    ticks_to_meter: int = 213
    
    @property
    def speed_to_dc_a(self) -> float:
        return self.dc_max - self.dc_min
    
    @property
    def speed_to_dc_b(self) -> float:
        return self.dc_min

    @property
    def speed_factor_dist(self) -> np.ndarray:
        return np.array([
            [0.00, 0.00],
            [0.25, 0.10],
            [0.50, 0.15],
            [0.75, 0.20],
            [1.00, 0.30],
            [1.25, 0.50],
            [1.50, 0.70],
            [1.75, 0.90],
            [2.00, 1.00]
        ])

    @property
    def speed_factor_ang(self) -> np.ndarray:
        return np.array([
            [0.00, 1.500],
            [10.0, 1.200],
            [20.0, 1.000],
            [30.0, 0.950],
            [40.0, 0.900],
            [50.0, 0.900]
        ])


@dataclass
class NavigationConfig:
    """Navigation and pathfinding configuration"""
    # Corner avoidance
    avoid_corner_max_angle: int = 30
    avoid_corner_min_distance: float = 2.5
    avoid_corner_scale_factor: float = 1.2
    
    # Hitbox
    hitbox_h1: float = 0.11
    hitbox_h2: float = 0.31
    hitbox_w: float = 0.11
    
    # Speed control
    aggressiveness: float = 1.3
    aperture_angle: int = 20
    
    # Reverse behavior
    min_length: float = 0.28
    max_length: float = 0.38
    min_points_to_trigger: int = 8
    reverse_check_counter: int = 8
    pwm_reverse: float = 7.0
    
    @property
    def lerp_map_length(self) -> np.ndarray:
        factor = np.array([
            [0.00, 0.00],
            [0.80, 0.30],
            [1.50, 1.00]
        ])
        factor[:, 1] = self.min_length + (self.max_length - self.min_length) * factor[:, 1]
        return factor
    

@dataclass
class SafetyConfig:
    """Safety and collision detection configuration"""
    minimum_front_distance: float = 0.15
    back_distance: float = 15.0
    wheel_stopped_threshold: float = 0.02  # m/s
    collision_time_threshold: float = 0.5  # seconds
    stop_distance: float = 0.30
    slow_distance: float = 0.80
    

@dataclass
class VisualizationConfig:
    """Visualization and plotting configuration"""
    enable_live_plot: bool = False
    enable_algorithm_view: bool = True
    plot_update_rate: float = 0.05  # seconds
    

@dataclass
class VisionConfig:
    """Vision/YOLOv8 configuration"""
    enable: bool = True
    conf_threshold: float = 0.25
    camera_fov: float = 120.0
    stop_distance: float = 0.25
    slow_distance: float = 0.60
    every_n_frames: int = 3
    use_ncnn: bool = True
    model_path: Optional[str] = None

class ConfigLoader:
    """
    Centralized configuration loader and manager.
    Provides type-safe access to all configuration parameters.
    """
    
    def __init__(self, config_path: str = "new-config.json"):
        self.config_path = config_path
        self._raw_config: Dict[str, Any] = {}
        
        # Configuration objects
        self.general = GeneralConfig()
        self.lidar = LidarConfig()
        self.camera = CameraConfig()
        self.steering = SteeringConfig()
        self.motor = MotorConfig()
        self.serial = SerialConfig()
        self.navigation = NavigationConfig()
        self.safety = SafetyConfig()
        self.visualization = VisualizationConfig()
        self.vision = VisionConfig()
        
        # Load configuration
        self.load()
    
    def load(self) -> None:
        """Load configuration from file"""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    self._raw_config = json.load(f)
                logger.info(f"Configuration loaded from {self.config_path}")
            except (OSError, json.JSONDecodeError) as e:
                logger.exception("Error loading configuration from %s", self.config_path)
                self._raw_config = {}
        else:
            logger.warning(f"Configuration file not found: {self.config_path}")
            self._raw_config = {}
        
        # Populate configuration objects
        self._populate_configs()
    
    def _populate_configs(self) -> None:
        """Populate configuration objects from raw config"""
        # General
        general_cfg = self._raw_config.get("GENERAL", {})
        self.general.log_level = general_cfg.get("LOG_LEVEL", self.general.log_level)
        
        # LiDAR
        lidar_cfg = self._raw_config.get("LIDAR", {})
        self.lidar.baudrate = lidar_cfg.get("baudrate", self.lidar.baudrate)
        self.lidar.heading_offset_deg = lidar_cfg.get("heading_offset_deg", self.lidar.heading_offset_deg)
        self.lidar.point_timeout_ms = lidar_cfg.get("point_timeout_ms", self.lidar.point_timeout_ms)
        self.lidar.fov_filter = lidar_cfg.get("fov_filter", self.lidar.fov_filter)
        self.lidar.field_of_view_deg = lidar_cfg.get("field_of_view_deg", self.lidar.field_of_view_deg)
        self.lidar.convolution_size = lidar_cfg.get("convolution_size", self.lidar.convolution_size)
        self.lidar.lecture_max_distance = lidar_cfg.get("lecture_max_distance", self.lidar.lecture_max_distance)
        self.lidar.port = lidar_cfg.get("port", self.lidar.port)
        
        # Serial (Arduino)
        serial_cfg = self._raw_config.get("SERIAL", {})
        self.serial.port = serial_cfg.get("port", self.serial.port)
        self.serial.baudrate = serial_cfg.get("baudrate", self.serial.baudrate)
        
        # Camera
        camera_cfg = self._raw_config.get("CAMERA", {})
        self.camera.width = camera_cfg.get("width", self.camera.width)
        self.camera.height = camera_cfg.get("height", self.camera.height)
        self.camera.rotation = camera_cfg.get("rotation", self.camera.rotation)
        self.camera.offcenter = camera_cfg.get("offcenter", self.camera.offcenter)
        self.camera.min_detection_ratio = camera_cfg.get("min_detection_ratio", self.camera.min_detection_ratio)
        self.camera.reverse_color_threshold = camera_cfg.get("reverse_color_threshold", self.camera.reverse_color_threshold)
        
        self.camera.red_brighter_hsv_lower = camera_cfg.get("red_brighter_hsv_lower", self.camera.red_brighter_hsv_lower)
        self.camera.red_brighter_hsv_upper = camera_cfg.get("red_brighter_hsv_upper", self.camera.red_brighter_hsv_upper)
        self.camera.red_darker_hsv_lower = camera_cfg.get("red_darker_hsv_lower", self.camera.red_darker_hsv_lower)
        self.camera.red_darker_hsv_upper = camera_cfg.get("red_darker_hsv_upper", self.camera.red_darker_hsv_upper)
        self.camera.green_hsv_lower = camera_cfg.get("green_hsv_lower", self.camera.green_hsv_lower)
        self.camera.green_hsv_upper = camera_cfg.get("green_hsv_upper", self.camera.green_hsv_upper)
        
        # Steering
        steering_cfg = self._raw_config.get("STEERING", {})
        self.steering.limit = steering_cfg.get("limit", self.steering.limit)
        self.steering.dc_min = steering_cfg.get("dc_min", self.steering.dc_min)
        self.steering.dc_max = steering_cfg.get("dc_max", self.steering.dc_max)
        self.steering.channel = steering_cfg.get("channel", self.steering.channel)
        self.steering.frequency = steering_cfg.get("frequency", self.steering.frequency)
        
        # Motor
        motor_cfg = self._raw_config.get("MOTOR", {})
        self.motor.dc_min = motor_cfg.get("dc_min", self.motor.dc_min)
        self.motor.dc_max = motor_cfg.get("dc_max", self.motor.dc_max)
        self.motor.channel = motor_cfg.get("channel", self.motor.channel)
        self.motor.frequency = motor_cfg.get("frequency", self.motor.frequency)
        self.motor.neutral_dc = motor_cfg.get("neutral_dc", self.motor.neutral_dc)
        self.motor.ticks_to_meter = motor_cfg.get("ticks_to_meter", self.motor.ticks_to_meter)
        
        # Navigation
        nav_cfg = self._raw_config.get("NAVIGATION", {})
        self.navigation.avoid_corner_max_angle = nav_cfg.get("avoid_corner_max_angle", self.navigation.avoid_corner_max_angle)
        self.navigation.avoid_corner_min_distance = nav_cfg.get("avoid_corner_min_distance", self.navigation.avoid_corner_min_distance)
        self.navigation.avoid_corner_scale_factor = nav_cfg.get("avoid_corner_scale_factor", self.navigation.avoid_corner_scale_factor)
        self.navigation.hitbox_h1 = nav_cfg.get("hitbox_h1", self.navigation.hitbox_h1)
        self.navigation.hitbox_h2 = nav_cfg.get("hitbox_h2", self.navigation.hitbox_h2)
        self.navigation.hitbox_w = nav_cfg.get("hitbox_w", self.navigation.hitbox_w)
        self.navigation.aggressiveness = nav_cfg.get("aggressiveness", self.navigation.aggressiveness)
        self.navigation.aperture_angle = nav_cfg.get("aperture_angle", self.navigation.aperture_angle)
        self.navigation.min_length = nav_cfg.get("min_length", self.navigation.min_length)
        self.navigation.max_length = nav_cfg.get("max_length", self.navigation.max_length)
        self.navigation.min_points_to_trigger = nav_cfg.get("min_points_to_trigger", self.navigation.min_points_to_trigger)
        self.navigation.reverse_check_counter = nav_cfg.get("reverse_check_counter", self.navigation.reverse_check_counter)
        self.navigation.pwm_reverse = nav_cfg.get("pwm_reverse", self.navigation.pwm_reverse)
        
        # Safety
        safety_cfg = self._raw_config.get("SAFETY", {})
        self.safety.minimum_front_distance = safety_cfg.get("minimum_front_distance", self.safety.minimum_front_distance)
        self.safety.back_distance = safety_cfg.get("back_distance", self.safety.back_distance)
        self.safety.wheel_stopped_threshold = safety_cfg.get("wheel_stopped_threshold", self.safety.wheel_stopped_threshold)
        self.safety.collision_time_threshold = safety_cfg.get("collision_time_threshold", self.safety.collision_time_threshold)
        self.safety.stop_distance = safety_cfg.get("stop_distance", self.safety.stop_distance)
        self.safety.slow_distance = safety_cfg.get("slow_distance", self.safety.slow_distance)
        
        # Visualization
        viz_cfg = self._raw_config.get("VISUALIZATION", {})
        self.visualization.enable_live_plot = viz_cfg.get("enable_live_plot", self.visualization.enable_live_plot)
        self.visualization.enable_algorithm_view = viz_cfg.get("enable_algorithm_view", self.visualization.enable_algorithm_view)
        self.visualization.plot_update_rate = viz_cfg.get("plot_update_rate", self.visualization.plot_update_rate)
        
        # Vision
        vision_cfg = self._raw_config.get("VISION", {})
        self.vision.enable = vision_cfg.get("enable", self.vision.enable)
        self.vision.conf_threshold = vision_cfg.get("conf_threshold", self.vision.conf_threshold)
        self.vision.camera_fov = vision_cfg.get("camera_fov", self.vision.camera_fov)
        self.vision.stop_distance = vision_cfg.get("stop_distance", self.vision.stop_distance)
        self.vision.slow_distance = vision_cfg.get("slow_distance", self.vision.slow_distance)
        self.vision.every_n_frames = vision_cfg.get("every_n_frames", self.vision.every_n_frames)
        self.vision.use_ncnn = vision_cfg.get("use_ncnn", self.vision.use_ncnn)
        self.vision.model_path = vision_cfg.get("model_path", self.vision.model_path)
    
    def _get_value(self, key: str, default: T) -> T:
        """Get value from config with default fallback"""
        value = self._raw_config.get(key, default)
        
        # Type conversion if needed
        if value != default:
            try:
                return type(default)(value)
            except (ValueError, TypeError):
                logger.warning(f"Type conversion failed for {key}, using default")
                return default
        
        return value
    
    def save(self) -> None:
        """Save current configuration to file"""
        config_dict = {
            "GENERAL": asdict(self.general),
            "LIDAR": asdict(self.lidar),
            "CAMERA": asdict(self.camera),
            "STEERING": asdict(self.steering),
            "MOTOR": asdict(self.motor),
            "NAVIGATION": asdict(self.navigation),
            "SAFETY": asdict(self.safety),
            "VISUALIZATION": asdict(self.visualization),
            "VISION": asdict(self.vision),
        }
        
        try:
            with open(self.config_path, 'w') as f:
                json.dump(config_dict, f, indent=4)
            logger.info(f"Configuration saved to {self.config_path}")
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")


    def reload(self) -> None:
        """Reload configuration from file"""
        self.load()
    
    def get_category(self, category: ConfigCategory):
        """Get configuration object by category"""
        category_map = {
            ConfigCategory.GENERAL: self.general,
            ConfigCategory.LIDAR: self.lidar,
            ConfigCategory.CAMERA: self.camera,
            ConfigCategory.STEERING: self.steering,
            ConfigCategory.MOTOR: self.motor,
            ConfigCategory.NAVIGATION: self.navigation,
            ConfigCategory.SAFETY: self.safety,
            ConfigCategory.VISUALIZATION: self.visualization,
            ConfigCategory.VISION: self.vision,
        }
        return category_map.get(category)


# Global configuration instance
_config_instance: Optional[ConfigLoader] = None


def get_config(config_path: str = "new-config.json") -> ConfigLoader:
    """Get or create global configuration instance"""
    global _config_instance
    if _config_instance is None:
        _config_instance = ConfigLoader(config_path)
    return _config_instance


def reload_config() -> None:
    """Reload global configuration"""
    global _config_instance
    if _config_instance is not None:
        _config_instance.reload()


# if __name__ == "__main__":
#     # Test the configuration loader
#     config = ConfigLoader(sample_config_path := "sample-config.json")
    
#     print("=== Configuration Test ===")
#     print(f"Car Name: {config.general.car_name}")
#     print(f"LiDAR Baudrate: {config.lidar.baudrate}")
#     print(f"Camera Resolution: {config.camera.width}x{config.camera.height}")
#     print(f"Steering Limit: {config.steering.limit}")
#     print(f"Motor DC Range: {config.motor.dc_min} - {config.motor.dc_max}")
#     print(f"Hitbox: W={config.navigation.hitbox_w}, H1={config.navigation.hitbox_h1}, H2={config.navigation.hitbox_h2}")
#     print(f"Minimum Front Distance: {config.safety.minimum_front_distance}")
#     print(f"Visualization Enabled: {config.visualization.enable_live_plot}")
    