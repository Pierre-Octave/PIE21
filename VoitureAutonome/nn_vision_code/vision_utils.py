#!/usr/bin/env python3
"""
Vision utilities for standardized image handling
"""
import cv2
import numpy as np
import os
import sys

# Add parent dir to path to find algorithm.constants
_here = os.path.dirname(os.path.abspath(__file__))
_code = os.path.abspath(os.path.join(_here, '..', 'code'))
if _code not in sys.path:
    sys.path.insert(0, _code)

try:
    import algorithm.constants as constants
except ImportError:
    # Fallback if constants not available
    constants = None

def get_orientation_code():
    """Get cv2 rotation code from constants"""
    if not constants:
        return cv2.ROTATE_180
    
    orientation = getattr(constants, 'VISION_IMAGE_ORIENTATION', 'ROTATE_180')
    if orientation == "ROTATE_180":
        return cv2.ROTATE_180
    elif orientation == "ROTATE_90_CLOCKWISE":
        return cv2.ROTATE_90_CLOCKWISE
    elif orientation == "ROTATE_90_COUNTERCLOCKWISE":
        return cv2.ROTATE_90_COUNTERCLOCKWISE
    return None

def preprocess_frame(frame):
    """Apply standardized orientation fix to a raw BGR frame"""
    if frame is None:
        return None
    
    code = get_orientation_code()
    if code is not None:
        return cv2.rotate(frame, code)
    return frame

def load_image(path):
    """Load an image and apply standardized orientation fix"""
    img = cv2.imread(path)
    if img is None:
        return None
    return preprocess_frame(img)
