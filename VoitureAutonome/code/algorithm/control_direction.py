from config_loader import get_config
import numpy as np
from scipy.signal import convolve

def get_nonzero_points_in_hitbox(distances):
    if distances is None:
        raise ValueError("Error: LiDAR input is None.")

    x, y = convert_rad_to_xy(distances, np.arange(0, 360))

    config = get_config()
    mask_hitbox =  (y > 0) & (np.abs(y) <= config.navigation.hitbox_h1) & (np.abs(x) <= config.navigation.hitbox_w) & (y * x != 0.0)

    return x[mask_hitbox], y[mask_hitbox]

@staticmethod
def convert_rad_to_xy(distance, angle_rad):
    y = distance * np.cos(angle_rad)
    x = distance * np.sin(angle_rad)
    return x, y


def calculate_hitbox_polar(w, h1, h2):
    rad_raw_angles = np.linspace(0, 2*np.pi, num=360, endpoint=False)
    
    polar_coords = []
    polar_angles = []
    
    for theta in rad_raw_angles:
        c = np.cos(theta)
        s = np.sin(theta)
        
        candidates = []
        
        if abs(c) > 1e-14:
            x_side = w if c > 0 else -w
            t_x = x_side / c
            if t_x >= 0:
                y_at_x = s * t_x
                if -h2 <= y_at_x <= h1:
                    candidates.append(t_x)
        
        if abs(s) > 1e-14:
            y_side = h1 if s > 0 else -h2
            t_y = y_side / s
            if t_y >= 0:
                x_at_y = c * t_y
                
                if -w <= x_at_y <= w:
                    candidates.append(t_y)
        
        if len(candidates) == 0:
            d = 0.0
        else:
            t = min(candidates)
            d = t
        
        polar_coords.append(d)
        polar_angles.append(theta - np.pi/2)
    
    angle_indices = np.round(
        np.array(polar_angles) / (2 * np.pi / 360)
    ).astype(int) % 360
    
    new_d_linha = np.zeros_like(polar_coords)
    new_d_linha[angle_indices] = polar_coords
    
    return new_d_linha

_cached_hitbox_config = None
_cached_hitbox = None

def get_hitbox(config):
    global _cached_hitbox_config, _cached_hitbox
    current_cfg = (config.navigation.hitbox_w, config.navigation.hitbox_h1, config.navigation.hitbox_h2)
    if _cached_hitbox_config != current_cfg:
        _cached_hitbox = calculate_hitbox_polar(*current_cfg)
        _cached_hitbox_config = current_cfg
    return _cached_hitbox

def shrink_space(raw_lidar, config=None):
    if config is None: config = get_config()
    hitbox = get_hitbox(config)
    free_space_shrink_mask = raw_lidar > 0
    shrink_space_lidar = np.copy(raw_lidar)
    shrink_space_lidar[free_space_shrink_mask] -= hitbox[free_space_shrink_mask]
    
    # Clamp to prevent negative distances (when lidar reading < hitbox at that angle)
    shrink_space_lidar = np.clip(shrink_space_lidar, 0.0, None)
    
    return shrink_space_lidar

def compute_steer_from_lidar(shrinked_lidar, raw_lidar=None, config=None):
    """
    Compute steering from LiDAR data.
    
    Args:
        shrinked_lidar: 360-element array of shrinked distances (used for convolution/finding best angle)
        raw_lidar:      360-element array of raw distances (used for corner avoidance).
                        If None, shrinked_lidar is used for both.
        config:         Configuration object
    """
    if config is None: config = get_config()
    if raw_lidar is None: raw_lidar = shrinked_lidar
    
    filtreed_distances, filtreed_angles = convolution_filter(shrinked_lidar, config)
    target, _ = compute_angle(filtreed_distances, filtreed_angles, raw_lidar, config)
    steer = compute_steer(target, config)

    return steer, target, filtreed_distances, filtreed_angles

def compute_angle(filtred_distances, filtred_angles, raw_lidar, config=None):
    if config is None: config = get_config()
    target_angle = filtred_angles[np.argmax(filtred_distances)]
    delta = 0

    l_angle = 0
    r_angle = 0
    
    for index in range(config.navigation.avoid_corner_max_angle, 0, -1):
        l_dist = raw_lidar[(target_angle + index) % 360]
        r_dist = raw_lidar[(target_angle - index) % 360]

        if l_angle == 0 and l_dist < config.navigation.avoid_corner_min_distance:
            l_angle = index

        if r_angle == 0 and r_dist < config.navigation.avoid_corner_min_distance:
            r_angle = index
    
    if l_angle == r_angle:
        delta = 0
    elif l_angle > r_angle:
        # Left obstacle at wider angle, right obstacle closer to target → steer LEFT (+)
        delta = +config.navigation.avoid_corner_scale_factor * (config.navigation.avoid_corner_max_angle - r_angle)
    elif l_angle < r_angle:
        # Right obstacle at wider angle, left obstacle closer to target → steer RIGHT (-)
        delta = -config.navigation.avoid_corner_scale_factor * (config.navigation.avoid_corner_max_angle - l_angle)

    #print("delta = ", delta)
    
    target_angle += delta
    
    target_angle = (target_angle + 180) % 360 - 180
    
    return target_angle, delta

def compute_steer(alpha, config=None):
    if config is None: config = get_config()
    return np.sign(alpha) * lerp(np.abs(alpha), config.steering.steer_factor)

def convolution_filter(distances, config=None):
    if config is None: config = get_config()
    shift = config.lidar.field_of_view_deg // 2

    # Create a very peaked kernel with extremely strong center weighting
    # This will make obstacles in the center appear much closer
    
    kernel_size = config.lidar.convolution_size
    
    # Robust Symmetric Gaussian Filter
    # A Gaussian provides a mathematically perfectly centered, smooth window 
    # that naturally suppresses noise without creating artificial right/left steering biases.
    center = kernel_size // 2
    x = np.arange(kernel_size) - center
    
    # sigma = kernel_size / 6.0 provides a proper bell curve over the kernel window
    sigma = max(1.0, kernel_size / 6.0) 
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    
    # Normalize the kernel so weights sum to 1
    kernel /= kernel.sum()

    # Roll angles so the "front" starts around the middle
    angles = np.arange(0, 360)
    angles = np.roll(angles, shift)

    # Roll distances likewise
    distances = np.roll(distances, shift)
    
    # Convolve using our custom kernel
    distances = convolve(distances, kernel, mode="same")

    # Return only the portion corresponding to FIELD_OF_VIEW_DEG
    fov = config.lidar.field_of_view_deg
    return distances[:fov], angles[:fov]

def lerp(value: float, factor: np.ndarray) -> np.ndarray:
    indices = np.nonzero(value < factor[:, 0])[0]

    if len(indices) == 0:
        return factor[-1, 1]

    index = indices[0]

    delta = factor[index] - factor[index - 1]
    scale = (value - factor[index - 1, 0]) / delta[0]

    return factor[index - 1, 1] + scale * delta[1]

