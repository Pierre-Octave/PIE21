#!/usr/bin/env python3
"""
Dataset Collection Tool for YOLOv8 Training
Automated image capture for 1/10 scale RC car detection

Usage:
    python collect_dataset.py --mode auto --interval 2 --output dataset/raw_images
    python collect_dataset.py --mode manual --output dataset/raw_images
    python collect_dataset.py --mode video --input race_video.mp4 --output dataset/raw_images

After collection, annotate with Roboflow or CVAT, then use train_yolov8.py
"""

import cv2
import numpy as np
import os
import time
import argparse
from datetime import datetime
from pathlib import Path
from picamera2 import Picamera2
from typing import Optional


class DatasetCollector:
    """
    Automated dataset collection for training YOLOv8 on 1/10 scale cars
    """

    def __init__(self,
                 output_dir: str,
                 resolution: tuple = (640, 480),
                 use_camera: bool = True):
        """
        Initialize dataset collector

        Args:
            output_dir: Directory to save images
            resolution: Camera resolution (width, height)
            use_camera: Use Picamera2 (True) or load from file/video (False)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.resolution = resolution
        self.use_camera = use_camera
        self.image_count = 0

        # Setup camera if needed
        if use_camera:
            print("Initializing Picamera2...")
            self.picam2 = Picamera2()
            config = self.picam2.create_preview_configuration(
                main={"size": resolution}
            )
            self.picam2.configure(config)
            self.picam2.start()
            time.sleep(1)  # Camera warmup
            print(f"✓ Camera ready at {resolution[0]}x{resolution[1]}")

        # Create metadata file
        self.metadata_path = self.output_dir / "collection_metadata.txt"
        self._init_metadata()

    def _init_metadata(self):
        """Initialize metadata file"""
        with open(self.metadata_path, 'w') as f:
            f.write(f"Dataset Collection Started: {datetime.now()}\n")
            f.write(f"Resolution: {self.resolution[0]}x{self.resolution[1]}\n")
            f.write(f"Output Directory: {self.output_dir}\n")
            f.write("-" * 60 + "\n\n")

    def _log_metadata(self, filename: str, notes: str = ""):
        """Log image metadata"""
        with open(self.metadata_path, 'a') as f:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"{timestamp} | {filename} | {notes}\n")

    def capture_frame(self) -> np.ndarray:
        """Capture a single frame from camera"""
        if self.use_camera:
            frame = self.picam2.capture_array()
            # Flip to match your setup
            frame = cv2.flip(frame, 0)
            frame = cv2.flip(frame, 1)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            return frame
        else:
            raise ValueError("No camera initialized")

    def save_image(self, frame: np.ndarray, prefix: str = "img", notes: str = "") -> str:
        """
        Save image with automatic numbering

        Args:
            frame: Image to save
            prefix: Filename prefix
            notes: Metadata notes

        Returns:
            Saved filename
        """
        self.image_count += 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{prefix}_{timestamp}_{self.image_count:05d}.jpg"
        filepath = self.output_dir / filename

        cv2.imwrite(str(filepath), frame)
        self._log_metadata(filename, notes)

        return filename

    def collect_auto(self, interval: float = 2.0, duration: Optional[float] = None):
        """
        Automatic collection mode - capture at fixed intervals

        Args:
            interval: Seconds between captures
            duration: Total duration in seconds (None = infinite)
        """
        print(f"\n📸 AUTO CAPTURE MODE")
        print(f"   Interval: {interval}s")
        print(f"   Duration: {duration}s" if duration else "   Duration: Continuous")
        print(f"   Output: {self.output_dir}")
        print("\nPress 'q' to stop\n")

        start_time = time.time()
        last_capture = 0

        while True:
            current_time = time.time()
            elapsed = current_time - start_time

            # Check duration limit
            if duration and elapsed > duration:
                print(f"\n✓ Reached duration limit ({duration}s)")
                break

            # Capture at interval
            if current_time - last_capture >= interval:
                frame = self.capture_frame()

                # Add info overlay
                display_frame = frame.copy()
                info_text = f"Images: {self.image_count} | Time: {elapsed:.0f}s"
                cv2.putText(display_frame, info_text,
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                           0.7, (0, 255, 0), 2)

                # Save
                filename = self.save_image(frame, prefix="auto", notes=f"interval={interval}s")
                print(f"[{elapsed:6.1f}s] Saved: {filename}")

                last_capture = current_time

                # Display
                cv2.imshow('Dataset Collection - AUTO', display_frame)
            else:
                # Show live preview
                frame = self.capture_frame()
                display_frame = frame.copy()

                # Countdown to next capture
                time_to_next = interval - (current_time - last_capture)
                cv2.putText(display_frame, f"Next capture in: {time_to_next:.1f}s",
                           (10, display_frame.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                cv2.imshow('Dataset Collection - AUTO', display_frame)

            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n✓ Stopped by user")
                break

        cv2.destroyAllWindows()
        print(f"\n✓ Collection complete: {self.image_count} images saved")

    def collect_manual(self):
        """
        Manual collection mode - capture on spacebar press
        """
        print(f"\n📸 MANUAL CAPTURE MODE")
        print(f"   Output: {self.output_dir}")
        print("\nControls:")
        print("   SPACEBAR - Capture image")
        print("   'd' - Mark as distant car")
        print("   'c' - Mark as close car")
        print("   'o' - Mark as occluded")
        print("   'q' - Quit\n")

        notes = ""

        while True:
            frame = self.capture_frame()

            # Display with info
            display_frame = frame.copy()
            cv2.putText(display_frame, f"Images: {self.image_count}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, (0, 255, 0), 2)

            if notes:
                cv2.putText(display_frame, f"Notes: {notes}",
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                           0.6, (0, 255, 255), 2)

            cv2.imshow('Dataset Collection - MANUAL', display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord(' '):  # Spacebar
                filename = self.save_image(frame, prefix="manual", notes=notes)
                print(f"Saved: {filename} | {notes if notes else 'no notes'}")
                notes = ""  # Reset notes after capture
            elif key == ord('d'):
                notes = "distant_car"
                print("Notes: distant_car")
            elif key == ord('c'):
                notes = "close_car"
                print("Notes: close_car")
            elif key == ord('o'):
                notes = "occluded"
                print("Notes: occluded")

        cv2.destroyAllWindows()
        print(f"\n✓ Collection complete: {self.image_count} images saved")

    def collect_from_video(self, video_path: str, skip_frames: int = 30):
        """
        Extract frames from video file

        Args:
            video_path: Path to video file
            skip_frames: Extract every Nth frame
        """
        print(f"\n📸 VIDEO EXTRACTION MODE")
        print(f"   Video: {video_path}")
        print(f"   Skip frames: {skip_frames}")
        print(f"   Output: {self.output_dir}\n")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        print(f"Video info: {total_frames} frames @ {fps:.1f} FPS")

        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Extract every Nth frame
            if frame_idx % skip_frames == 0:
                # Resize if needed
                if frame.shape[1] != self.resolution[0]:
                    frame = cv2.resize(frame, self.resolution)

                filename = self.save_image(frame, prefix="video",
                                          notes=f"frame={frame_idx}")
                print(f"[{frame_idx:06d}/{total_frames}] Saved: {filename}")

                # Display
                display_frame = frame.copy()
                cv2.putText(display_frame, f"Frame: {frame_idx}/{total_frames}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                           0.7, (0, 255, 0), 2)
                cv2.imshow('Video Extraction', display_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            frame_idx += 1

        cap.release()
        cv2.destroyAllWindows()
        print(f"\n✓ Extraction complete: {self.image_count} images saved")

    def create_annotation_guide(self):
        """Create a guide for annotation"""
        guide_path = self.output_dir / "ANNOTATION_GUIDE.txt"

        with open(guide_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("ANNOTATION GUIDE FOR 1/10 SCALE RC CAR DATASET\n")
            f.write("=" * 60 + "\n\n")

            f.write("CLASSES:\n")
            f.write("  1. car - Any 1/10 scale RC car (TT02 chassis)\n")
            f.write("     - Include front, rear, and side views\n")
            f.write("     - Include partial occlusions\n")
            f.write("     - Must see at least 30% of car\n\n")

            f.write("ANNOTATION TOOLS:\n")
            f.write("  Option 1: Roboflow (recommended)\n")
            f.write("    - https://roboflow.com\n")
            f.write("    - Free tier available\n")
            f.write("    - Auto-annotation features\n")
            f.write("    - Export in YOLOv8 format\n\n")

            f.write("  Option 2: CVAT\n")
            f.write("    - https://www.cvat.ai\n")
            f.write("    - Open source\n")
            f.write("    - Export in YOLO format\n\n")

            f.write("ANNOTATION GUIDELINES:\n")
            f.write("  - Draw tight bounding boxes\n")
            f.write("  - Include entire visible car body\n")
            f.write("  - Don't include shadows\n")
            f.write("  - Occluded cars: box visible parts only\n")
            f.write("  - Blurry cars: still annotate if recognizable\n\n")

            f.write("DATASET STRUCTURE FOR TRAINING:\n")
            f.write("  dataset/\n")
            f.write("  ├── images/\n")
            f.write("  │   ├── train/    (80% of images)\n")
            f.write("  │   └── val/      (20% of images)\n")
            f.write("  ├── labels/\n")
            f.write("  │   ├── train/    (YOLO format: class x y w h)\n")
            f.write("  │   └── val/\n")
            f.write("  └── data.yaml    (dataset config)\n\n")

            f.write("NEXT STEPS:\n")
            f.write("  1. Upload images to annotation tool\n")
            f.write("  2. Draw bounding boxes for all cars\n")
            f.write("  3. Export in YOLOv8 format\n")
            f.write("  4. Run: python train_yolov8.py --data dataset/data.yaml\n")
            f.write("=" * 60 + "\n")

        print(f"✓ Annotation guide created: {guide_path}")

    def cleanup(self):
        """Cleanup resources"""
        if self.use_camera and hasattr(self, 'picam2'):
            self.picam2.stop()


def main():
    parser = argparse.ArgumentParser(description="Dataset Collection for YOLOv8 Training")
    parser.add_argument('--mode', type=str, default='manual',
                       choices=['auto', 'manual', 'video'],
                       help='Collection mode')
    parser.add_argument('--output', type=str, default='dataset/raw_images',
                       help='Output directory')
    parser.add_argument('--interval', type=float, default=2.0,
                       help='Capture interval in seconds (auto mode)')
    parser.add_argument('--duration', type=float, default=None,
                       help='Total duration in seconds (auto mode)')
    parser.add_argument('--input', type=str, default=None,
                       help='Input video file (video mode)')
    parser.add_argument('--skip-frames', type=int, default=30,
                       help='Extract every Nth frame (video mode)')
    parser.add_argument('--resolution', type=str, default='640x480',
                       help='Camera resolution (WIDTHxHEIGHT)')

    args = parser.parse_args()

    # Parse resolution
    try:
        width, height = map(int, args.resolution.split('x'))
        resolution = (width, height)
    except:
        print(f"Invalid resolution: {args.resolution}")
        resolution = (640, 480)

    # Initialize collector
    use_camera = args.mode != 'video'
    collector = DatasetCollector(
        output_dir=args.output,
        resolution=resolution,
        use_camera=use_camera
    )

    try:
        # Run collection based on mode
        if args.mode == 'auto':
            collector.collect_auto(
                interval=args.interval,
                duration=args.duration
            )
        elif args.mode == 'manual':
            collector.collect_manual()
        elif args.mode == 'video':
            if not args.input:
                print("Error: --input required for video mode")
                return
            collector.collect_from_video(
                video_path=args.input,
                skip_frames=args.skip_frames
            )

        # Create annotation guide
        collector.create_annotation_guide()

    finally:
        collector.cleanup()

    print("\n" + "=" * 60)
    print(f"✓ Dataset collection complete!")
    print(f"  Images saved: {collector.image_count}")
    print(f"  Location: {collector.output_dir}")
    print(f"\nNext steps:")
    print(f"  1. Review images in {collector.output_dir}")
    print(f"  2. Read {collector.output_dir}/ANNOTATION_GUIDE.txt")
    print(f"  3. Annotate images with Roboflow or CVAT")
    print(f"  4. Train model with: python train_yolov8.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
