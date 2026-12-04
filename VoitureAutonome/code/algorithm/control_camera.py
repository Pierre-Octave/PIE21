import cv2
from enum import Enum
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import os
from config_loader import get_config


class Color(Enum):
    RED = "RED"
    GREEN = "GREEN"
    NONE = "Undefined"


class ColorDetectionStatus(Enum):
    """Raw camera perception: what the camera physically sees."""
    RED_LEFT_GREEN_RIGHT = "RED TO THE LEFT AND GREEN TO THE RIGHT"
    GREEN_LEFT_RED_RIGHT = "GREEN TO THE LEFT AND RED TO THE RIGHT"
    ONLY_RED  = "ONLY SEE RED"
    ONLY_GREEN = "ONLY SEE GREEN"
    NONE = "NO COLOR DETECTED"


class DetectionStatus(Enum):
    """
    Semantic wall status as interpreted by the algorithm.

    Mapping (depends on config.camera.left_wall_color):
    ┌────────────────────────┬──────────────────────────────────────────┐
    │ Member name            │ Meaning                                  │
    ├────────────────────────┼──────────────────────────────────────────┤
    │ WALLS_ON_CORRECT_SIDE  │ Both walls visible, correct orientation  │
    │ WALLS_ON_WRONG_SIDE    │ Both walls visible → U-turn needed       │
    │ LEFT_WALL_VISIBLE      │ Only the left wall seen                  │
    │ RIGHT_WALL_VISIBLE     │ Only the right wall seen                 │
    │ NONE                   │ No color detected                        │
    └────────────────────────┴──────────────────────────────────────────┘
    """
    WALLS_ON_CORRECT_SIDE = "WALLS ON CORRECT SIDE"
    WALLS_ON_WRONG_SIDE   = "WALLS ON WRONG SIDE"
    LEFT_WALL_VISIBLE     = "ONLY LEFT WALL VISIBLE"
    RIGHT_WALL_VISIBLE    = "ONLY RIGHT WALL VISIBLE"
    NONE                  = "NO COLOR DETECTED"


def color_to_detection_status(detection: ColorDetectionStatus) -> DetectionStatus:
    """
    Map a raw ColorDetectionStatus to a semantic DetectionStatus,
    taking into account which physical color is on the left wall.
    """
    camera_cfg = get_config().camera
    if camera_cfg.left_wall_color.upper() == "GREEN":
        mapping = {
            ColorDetectionStatus.ONLY_GREEN:           DetectionStatus.LEFT_WALL_VISIBLE,
            ColorDetectionStatus.ONLY_RED:             DetectionStatus.RIGHT_WALL_VISIBLE,
            ColorDetectionStatus.GREEN_LEFT_RED_RIGHT: DetectionStatus.WALLS_ON_CORRECT_SIDE,
            ColorDetectionStatus.RED_LEFT_GREEN_RIGHT: DetectionStatus.WALLS_ON_WRONG_SIDE,
        }
    else:  # left wall is RED
        mapping = {
            ColorDetectionStatus.ONLY_RED:             DetectionStatus.LEFT_WALL_VISIBLE,
            ColorDetectionStatus.ONLY_GREEN:           DetectionStatus.RIGHT_WALL_VISIBLE,
            ColorDetectionStatus.RED_LEFT_GREEN_RIGHT: DetectionStatus.WALLS_ON_CORRECT_SIDE,
            ColorDetectionStatus.GREEN_LEFT_RED_RIGHT: DetectionStatus.WALLS_ON_WRONG_SIDE,
        }
    return mapping.get(detection, DetectionStatus.NONE)


def convert_to_hsv(frame):
    if frame is None:
        return None

    try:
        return cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    except Exception as e:
        print(f"Error converting to HSV: {e}")
        return None


def create_color_masks(frame_hsv,
                       red_brighter=None,
                       red_darker=None,
                       green_range=None):
    """
    Create masks for red and green colors.

    Args:
        frame_hsv:    HSV frame
        red_brighter: optional tuple (lower, upper) as np.arrays
        red_darker:   optional tuple (lower, upper) as np.arrays
        green_range:  optional tuple (lower, upper) as np.arrays

    Returns:
        tuple: (red_mask, green_mask) or (None, None) if frame is invalid
    """
    if frame_hsv is None:
        return None, None

    if red_brighter is None:
        camera_cfg = get_config().camera
        red_brighter = (np.array(camera_cfg.red_brighter_hsv_lower),
                        np.array(camera_cfg.red_brighter_hsv_upper))
    if red_darker is None:
        camera_cfg = get_config().camera
        red_darker = (np.array(camera_cfg.red_darker_hsv_lower),
                      np.array(camera_cfg.red_darker_hsv_upper))
    if green_range is None:
        camera_cfg = get_config().camera
        green_range = (np.array(camera_cfg.green_hsv_lower),
                       np.array(camera_cfg.green_hsv_upper))

    try:
        mask_r1 = cv2.inRange(frame_hsv, red_brighter[0], red_brighter[1])
        mask_r2 = cv2.inRange(frame_hsv, red_darker[0],   red_darker[1])
        mask_g  = cv2.inRange(frame_hsv, green_range[0],  green_range[1])
        mask_r  = cv2.bitwise_or(mask_r1, mask_r2)

        return mask_r, mask_g
    except Exception as e:
        print(f"Error creating color masks: {e}")
        return None, None


def calculate_color_positions(mask_r, mask_g):
    if mask_r is None or mask_g is None:
        return -1, -1

    try:
        stack_r = np.column_stack(np.where(mask_r > 0))
        avg_r = np.mean(stack_r[:, 1]) if stack_r.size > 0 else -1

        stack_g = np.column_stack(np.where(mask_g > 0))
        avg_g = np.mean(stack_g[:, 1]) if stack_g.size > 0 else -1

        return avg_r, avg_g
    except Exception as e:
        print(f"Error calculating color positions: {e}")
        return -1, -1


def calculate_color_ratios(mask_r, mask_g, width, height):
    if mask_r is None or mask_g is None:
        return 0, 0

    try:
        ratio_r = 100 * np.count_nonzero(mask_r) / (width * height)
        ratio_g = 100 * np.count_nonzero(mask_g) / (width * height)
        return ratio_r, ratio_g
    except Exception as e:
        print(f"Error calculating color ratios: {e}")
        return 0, 0


def determine_detection_status(width: int, offcenter: float,
                               avg_r: float, avg_g: float,
                               ratio_r: float, ratio_g: float,
                               min_ratio=None) -> DetectionStatus:
    if min_ratio is None:
        min_ratio = get_config().camera.min_detection_ratio

    center = width / 2
    margin = width * offcenter

    red_detected   = avg_r != -1 and ratio_r >= min_ratio
    green_detected = avg_g != -1 and ratio_g >= min_ratio

    def is_left(x):  return x < center - margin
    def is_right(x): return x > center + margin

    # Both colors detected
    if red_detected and green_detected:
        raw = (ColorDetectionStatus.RED_LEFT_GREEN_RIGHT
               if avg_r < avg_g
               else ColorDetectionStatus.GREEN_LEFT_RED_RIGHT)
        return color_to_detection_status(raw)

    # Only red detected – try to deduce position of green wall
    if red_detected:
        if is_left(avg_r):
            return color_to_detection_status(ColorDetectionStatus.RED_LEFT_GREEN_RIGHT)
        elif is_right(avg_r):
            return color_to_detection_status(ColorDetectionStatus.GREEN_LEFT_RED_RIGHT)
        return color_to_detection_status(ColorDetectionStatus.ONLY_RED)

    # Only green detected – try to deduce position of red wall
    if green_detected:
        if is_right(avg_g):
            return color_to_detection_status(ColorDetectionStatus.RED_LEFT_GREEN_RIGHT)
        elif is_left(avg_g):
            return color_to_detection_status(ColorDetectionStatus.GREEN_LEFT_RED_RIGHT)
        return color_to_detection_status(ColorDetectionStatus.ONLY_GREEN)

    return DetectionStatus.NONE


def create_overlay_visualization(frame, mask_r, mask_g, avg_r, avg_g, status):
    if frame is None or mask_r is None or mask_g is None:
        return None

    try:
        vis_frame = frame.copy()

        red_overlay   = np.zeros_like(vis_frame)
        green_overlay = np.zeros_like(vis_frame)

        # Direct boolean indexing – cleaner than the old 3D-mask approach
        # Check if the frame has an alpha channel (RGBA) to prevent numpy broadcasting errors
        channels = vis_frame.shape[2] if len(vis_frame.shape) > 2 else 3
        if channels == 4:
            red_color = (255, 0, 0, 255)
            green_color = (0, 255, 0, 255)
        else:
            red_color = (255, 0, 0)
            green_color = (0, 255, 0)

        red_overlay[mask_r > 0]   = red_color
        green_overlay[mask_g > 0] = green_color

        vis_frame = cv2.addWeighted(vis_frame, 1, red_overlay,   0.3, 0)
        vis_frame = cv2.addWeighted(vis_frame, 1, green_overlay, 0.3, 0)

        h = vis_frame.shape[0]
        if avg_r != -1:
            cv2.line(vis_frame, (int(avg_r), 0), (int(avg_r), h), (255, 0, 0), 2)
        if avg_g != -1:
            cv2.line(vis_frame, (int(avg_g), 0), (int(avg_g), h), (0, 255, 0), 2)

        return vis_frame

    except Exception as e:
        print(f"Error creating visualization: {e}")
        return frame


def extract_info(frame, width, height):
    """
    Process frame and extract color information.

    Args:
        frame:  RGB frame
        width:  Frame width
        height: Frame height

    Returns:
        tuple: (avg_r, avg_g, ratio_r, ratio_g, detection_status, processing_results)
    """
    if frame is None:
        return -1, -1, 0, 0, DetectionStatus.NONE

    try:
        frame_hsv = convert_to_hsv(frame)
        if frame_hsv is None:
            return -1, -1, 0, 0, DetectionStatus.NONE

        mask_r, mask_g = create_color_masks(frame_hsv)
        if mask_r is None or mask_g is None:
            return -1, -1, 0, 0, DetectionStatus.NONE

        avg_r, avg_g = calculate_color_positions(mask_r, mask_g)
        ratio_r, ratio_g = calculate_color_ratios(mask_r, mask_g, width, height)

        camera_cfg = get_config().camera
        detection_status = determine_detection_status(
            width, camera_cfg.offcenter,
            avg_r, avg_g,
            ratio_r, ratio_g
        )

        processing_results = {
            'frame_hsv': frame_hsv,
            'mask_r':    mask_r,
            'mask_g':    mask_g,
            'avg_r':     avg_r,
            'avg_g':     avg_g,
            'ratio_r':   ratio_r,
            'ratio_g':   ratio_g,
            'status':    detection_status,
            'frame':     frame
        }

        return avg_r, avg_g, ratio_r, ratio_g, detection_status, processing_results

    except Exception as e:
        print(f"Error processing camera stream: {e}")
        return -1, -1, 0, 0, DetectionStatus.NONE