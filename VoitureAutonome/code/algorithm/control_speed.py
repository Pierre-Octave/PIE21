from config_loader import get_config
import numpy as np

def compute_speed(convoluted_lidar, target_angle: float, config= None, speed_table=None):
    if config is None: config = get_config()
    """
    Compute target speed based on target steering angle and frontal LiDAR distance.
    Speed is determined by linear interpolation of a user-defined table (angle, speed).
    
    Args:
        convoluted_lidar: array of 360 distances (meters) after shrinking and filtering.
        target_angle: steering angle (degrees) from compute_steer_from_lidar.
        speed_table: list of (angle_deg, speed_mps) tuples.
                     If None, a default table is used.
    Returns:
        target speed (m/s)
    """
    # Default speed table: (angle_deg, speed_mps)
    if speed_table is None:
        speed_table = [
            (0.0,  1.3),   # straight → max speed
            (10.0, 1.2),
            (20.0, 1.0),
            (30.0, 0.9),
            (40.0, 0.8),
            (50.0, 0.8),
            (60.0, 0.7),
            (70.0, 0.7),
            (80.0, 0.6),
            (90.0, 0.6),   # sharp turn → minimal speed
        ]
    
    # 1. Compute speed from angle using linear interpolation
    angle_magnitude = abs(target_angle)
    
    # Extract angles and speeds from table
    angles = np.array([p[0] for p in speed_table])
    speeds = np.array([p[1] for p in speed_table])
    
    # Interpolate (clip to table range)
    angle_clipped = np.clip(angle_magnitude, angles[0], angles[-1])
    speed = np.interp(angle_clipped, angles, speeds)
    
    # 2. Frontal distance adjustment (unchanged)
    STOP_DISTANCE = config.safety.stop_distance  # Distance in m to stop completely
    SLOW_DISTANCE = config.safety.slow_distance  # Distance in m to start slowing down
    
    front_indices = list(range(350, 360)) + list(range(0, 11))
    front_data = [convoluted_lidar[i] for i in front_indices if convoluted_lidar[i] > 0]
    
    if len(front_data) > 0:
        front_distance = sum(front_data) / len(front_data)
    else:
        front_distance = float('inf')
    
    if front_distance <= STOP_DISTANCE:
        return 0.0
    elif front_distance < SLOW_DISTANCE:
        distance_factor = (front_distance - STOP_DISTANCE) / (SLOW_DISTANCE - STOP_DISTANCE)
        speed *= distance_factor
    
    return speed