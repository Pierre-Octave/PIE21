import numpy as np


class FakeCamera:
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        # Create a test image (black frame with a white rectangle)
        self.frame = np.zeros((height, width, 3), dtype=np.uint8)
        self.frame[100:380, 150:490] = [255, 255, 255]  # White rectangle

    def create_preview_configuration(self, main=None, lores=None):
        """Mock method to match Picamera2 interface"""
        return {}

    def configure(self, config):
        """Mock method to match Picamera2 interface"""
        pass

    def capture_array(self):
        """Capture and return the current frame"""
        return self.frame.copy()

    def start(self):
        """Start the fake camera"""
        print("FakeCamera started")

    def close(self):
        """Close the fake camera"""
        print("FakeCamera closed")
    