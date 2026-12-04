"""
interface_camera.py — Interface caméra pour Raspberry Pi (Picamera2).
Fallback automatique vers FakeCamera si Picamera2 est absent (PC de dev).
"""

from algorithm.interfaces import CameraInterface
from algorithm.control_camera import *
import numpy as np
import cv2
import algorithm.voiture_logger as voiture_logger
from config_loader import get_config
from FakeCamera import FakeCamera

try:
    from picamera2 import Picamera2
except ImportError:
    Picamera2 = None


class RealCameraInterface(CameraInterface):

    def __init__(self):
        self.logger = voiture_logger.CentralLogger(sensor_name="RealCamera")

        config = get_config()
        cam_cfg = config.camera

        self.width    = cam_cfg.width
        self.height   = cam_cfg.height
        self.rotation = getattr(cam_cfg, "rotation", 0)

        self.picam2 = None
        try:
            if Picamera2 is None:
                raise ImportError("picamera2 not installed")
            self.picam2 = Picamera2()
            cam_config = self.picam2.create_preview_configuration(
                main={"size": (self.width, self.height)},
                lores={"size": (self.width, self.height)},
            )
            self.picam2.configure(cam_config)
            self.picam2.start()
            self.logger.logConsole("Camera initialization successful (Picamera2)")
        except (ImportError, Exception) as e:
            self.logger.logConsole(f"Picamera2 not available ({e}), using FakeCamera fallback")
            self.picam2 = FakeCamera(self.width, self.height)

    # ---- Abstract method implementations ----

    def get_camera_frame(self) -> np.ndarray:
        """Captures and returns a camera frame (BGR numpy array)."""
        try:
            frame = self.picam2.capture_array()
            if frame is None:
                self.logger.logConsole("Camera frame could not be captured")
                return None

            # Picamera2 on Raspberry Pi natively returns BGR in most setups!
            # Converting to BGR was flipping Red and Blue channels, breaking the HSV masks.

            if self.rotation == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif self.rotation == 90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif self.rotation == 270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            return frame

        except Exception as e:
            self.logger.logConsole(f"Error capturing camera frame: {e}")
            return None

    def get_resolution(self) -> tuple:
        """Returns the camera resolution as (width, height)."""
        return self.width, self.height

    def stop(self):
        """Stops the camera."""
        self.cleanup()

    def cleanup(self):
        """Releases all camera resources."""
        try:
            if hasattr(self.picam2, 'close'):
                self.picam2.close()
            self.logger.logConsole("Camera resources cleaned up")
        except Exception as e:
            self.logger.logConsole(f"Error cleaning up camera resources: {e}")


if __name__ == "__main__":
    try:
        print("Starting camera debug interface...")
        camera = RealCameraInterface()

        while True:
            frame = camera.get_camera_frame()
            if frame is not None:
                cv2.imshow("Camera", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break

    except Exception as e:
        print(f"Error starting camera: {e}")
    finally:
        try:
            camera.cleanup()
            cv2.destroyAllWindows()
            print("Camera resources cleaned up")
        except Exception:
            pass