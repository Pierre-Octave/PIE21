#!/usr/bin/env python3
"""
benchmark_tracking.py — Vision pipeline benchmark for the autonomous race car.

Measures latency and throughput of each stage independently:
  - YOLO/NCNN detection alone
  - IoU tracker (current default)
  - Centroid tracker (lightweight alternative)
  - ByteTrack (advanced, with motion prediction)
  - LiDAR fusion step only

Works without a camera: loads images from vision_code/photos/ or generates
synthetic frames on the fly.  NCNN sections are skipped gracefully if the
ncnn package is not installed.

Run from the vision_code/ directory:
    python benchmark_tracking.py
    python benchmark_tracking.py --frames 100
    python benchmark_tracking.py --resolution 320 180
    python benchmark_tracking.py --photos-dir /path/to/images
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import glob as _glob
from typing import List, Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

DEFAULT_FRAMES   = 60      # frames per benchmark run
DEFAULT_WARMUP   = 10      # frames discarded before timing starts
DEFAULT_WIDTH    = 640
DEFAULT_HEIGHT   = 360
DEFAULT_MODEL    = "nn/yolov8n_ncnn_model"
DEFAULT_PHOTOS   = "photos"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vision pipeline benchmark")
    p.add_argument("--frames",      type=int,   default=DEFAULT_FRAMES,
                   help=f"Frames per benchmark run (default {DEFAULT_FRAMES})")
    p.add_argument("--warmup",      type=int,   default=DEFAULT_WARMUP,
                   help=f"Warmup frames before timing (default {DEFAULT_WARMUP})")
    p.add_argument("--resolution",  type=int,   nargs=2, metavar=("W", "H"),
                   default=[DEFAULT_WIDTH, DEFAULT_HEIGHT],
                   help=f"Frame resolution (default {DEFAULT_WIDTH} {DEFAULT_HEIGHT})")
    p.add_argument("--model-dir",   type=str,   default=DEFAULT_MODEL,
                   help=f"Path to NCNN model directory (default {DEFAULT_MODEL})")
    p.add_argument("--photos-dir",  type=str,   default=DEFAULT_PHOTOS,
                   help=f"Directory with test images (default {DEFAULT_PHOTOS})")
    p.add_argument("--conf",        type=float, default=0.25,
                   help="Detection confidence threshold (default 0.25)")
    p.add_argument("--no-lidar",    action="store_true",
                   help="Skip LiDAR fusion benchmark steps")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Frame source
# ---------------------------------------------------------------------------

def load_frames(photos_dir: str, width: int, height: int, n: int) -> List[np.ndarray]:
    """
    Load real images from photos_dir (resized to width×height, BGR).
    If fewer than n images are found, cycles them.  If none are found,
    generates synthetic frames with random coloured rectangles.
    """
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    paths: List[str] = []
    for ext in extensions:
        paths.extend(_glob.glob(os.path.join(photos_dir, ext)))
        paths.extend(_glob.glob(os.path.join(photos_dir, ext.upper())))

    if paths:
        raw = []
        for p in paths:
            img = cv2.imread(p)
            if img is not None:
                raw.append(cv2.resize(img, (width, height)))
        if raw:
            frames = [raw[i % len(raw)] for i in range(n)]
            print(f"  Loaded {len(raw)} real image(s) from {photos_dir!r}, "
                  f"cycling to {n} frames.")
            return frames

    # Fallback: synthetic frames
    print(f"  No images found in {photos_dir!r} — generating {n} synthetic frames.")
    frames = []
    rng = np.random.default_rng(42)
    for _ in range(n):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # background road-grey
        frame[:] = (50, 50, 50)
        # 1–2 random car-like rectangles
        for _ in range(rng.integers(0, 3)):
            x1 = int(rng.integers(0, width  - 60))
            y1 = int(rng.integers(height // 2, height - 40))
            w  = int(rng.integers(40, 100))
            h  = int(rng.integers(30, 80))
            colour = tuple(int(c) for c in rng.integers(80, 255, 3))
            cv2.rectangle(frame, (x1, y1), (x1 + w, y1 + h), colour, -1)
        frames.append(frame)
    return frames


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

class _Timer:
    """Accumulates per-call durations and reports statistics."""

    def __init__(self, name: str):
        self.name   = name
        self.times: List[float] = []

    def record(self, elapsed_s: float):
        self.times.append(elapsed_s * 1000.0)  # store in ms

    def stats(self):
        if not self.times:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "fps": 0.0}
        a = np.array(self.times)
        mean = float(np.mean(a))
        return {
            "mean": mean,
            "std":  float(np.std(a)),
            "min":  float(np.min(a)),
            "max":  float(np.max(a)),
            "fps":  1000.0 / mean if mean > 0 else 0.0,
        }


def _print_row(label: str, s: dict, note: str = ""):
    note_str = f"  ({note})" if note else ""
    print(
        f"  {label:<22} | "
        f"{s['mean']:7.1f} ± {s['std']:5.1f} ms | "
        f"min {s['min']:6.1f} | max {s['max']:6.1f} | "
        f"{s['fps']:5.1f} FPS"
        f"{note_str}"
    )


def _print_header():
    print(
        f"  {'Stage':<22} | "
        f"{'Mean ± Std':>16} | "
        f"{'Min':>10} | {'Max':>10} | "
        f"{'FPS':>8}"
    )
    print("  " + "-" * 78)


# ---------------------------------------------------------------------------
# Benchmark sections
# ---------------------------------------------------------------------------

def benchmark_detection(detector, frames: List[np.ndarray],
                         warmup: int) -> _Timer:
    t = _Timer("detect")
    for i, frame in enumerate(frames):
        t0 = time.perf_counter()
        detector.detect_image(frame)
        elapsed = time.perf_counter() - t0
        if i >= warmup:
            t.record(elapsed)
    return t


def benchmark_tracker(tracker_mode: str,
                       detector,
                       frames: List[np.ndarray],
                       lidar_batches: Optional[List[np.ndarray]],
                       warmup: int,
                       conf_threshold: float,
                       track_buffer: int = 30) -> tuple:
    """
    Runs the full detect + track pipeline for a given tracker mode.

    Returns (detect_timer, track_timer, total_timer)
    """
    from car_tracker import CarTracker

    # Build a CarTracker that wraps the already-loaded detector.
    # We monkey-patch the detector in to avoid re-loading the model.
    # use_ncnn=True, model_path is a dummy (not reloaded).
    use_bytetrack = (tracker_mode == "bytetrack")
    use_centroid  = (tracker_mode == "centroid")

    # We need a real CarTracker instance but bypass its model loading.
    # Strategy: load with a real path (already done), then swap the detector.
    tracker = _make_tracker_with_detector(
        detector, use_bytetrack, use_centroid,
        conf_threshold, track_buffer
    )

    t_detect = _Timer(f"detect ({tracker_mode})")
    t_track  = _Timer(f"track  ({tracker_mode})")
    t_total  = _Timer(f"total  ({tracker_mode})")

    vehicle_class_ids = [2, 3, 5, 7]

    for i, frame in enumerate(frames):
        lidar = lidar_batches[i] if lidar_batches else None

        t0 = time.perf_counter()

        # ---- Detection ----
        detections = detector.detect_image(frame)
        t1 = time.perf_counter()

        # ---- Vehicle filter ----
        vehicle_dets = [d for d in detections
                        if d.get("class_id", -1) in vehicle_class_ids]

        # ---- Tracking ----
        if use_bytetrack:
            tracked = tracker.bytetracker.update(vehicle_dets, i)
            det_boxes  = [[t.bbox[0], t.bbox[1], t.bbox[2], t.bbox[3]] for t in tracked]
            det_confs  = [t.confidence for t in tracked]
            track_ids  = [t.track_id  for t in tracked]
        else:
            det_boxes = []
            det_confs = []
            for det in vehicle_dets:
                x, y, w, h = det["box"]
                det_boxes.append([x, y, x + w, y + h])
                det_confs.append(det["confidence"])
            if use_centroid:
                track_ids = tracker._match_detections_centroid(det_boxes)
            else:
                track_ids = tracker._match_detections_to_tracks(det_boxes, det_confs)

        t2 = time.perf_counter()

        if i >= warmup:
            t_detect.record(t1 - t0)
            t_track.record(t2 - t1)
            t_total.record(t2 - t0)

    return t_detect, t_track, t_total


def benchmark_lidar_fusion(detector,
                            frames: List[np.ndarray],
                            lidar_batches: List[np.ndarray],
                            warmup: int) -> _Timer:
    """
    Measures only the LiDAR fusion step (_get_lidar_distance_at_bbox),
    called once per detection per frame.
    """
    from car_tracker import CarTracker
    tracker = _make_tracker_with_detector(detector, False, False, 0.25, 30)
    vehicle_class_ids = [2, 3, 5, 7]
    t = _Timer("lidar_fusion")

    for i, (frame, lidar) in enumerate(zip(frames, lidar_batches)):
        detections = detector.detect_image(frame)
        fh, fw = frame.shape[:2]

        # Pre-compute bboxes
        bboxes = []
        for det in detections:
            if det.get("class_id", -1) not in vehicle_class_ids:
                continue
            x, y, w, h = det["box"]
            bboxes.append((x, y, x + w, y + h))

        t0 = time.perf_counter()
        for bbox in bboxes:
            tracker._get_lidar_distance_at_bbox(bbox, lidar, fw)
        elapsed = time.perf_counter() - t0

        if i >= warmup:
            t.record(elapsed)

    return t


def _make_tracker_with_detector(detector, use_bytetrack: bool,
                                  use_centroid: bool,
                                  conf_threshold: float,
                                  track_buffer: int):
    """
    Creates a CarTracker whose internal detector is already initialised
    (bypasses model loading by injecting the detector directly).
    """
    from car_tracker import CarTracker

    # Dummy path — init will try to load but we intercept after
    class _DummyTracker(CarTracker):
        def __init__(self):
            # Minimal init without loading model
            self.use_ncnn       = True
            self.use_bytetrack  = use_bytetrack
            self.use_centroid   = use_centroid and not use_bytetrack
            self.camera_fov     = 62.2
            self.conf_threshold = conf_threshold
            self.nms_threshold  = 0.45
            self.track_buffer   = track_buffer
            self.centroid_max_dist = 80
            self.vehicle_class_ids = [2, 3, 5, 7]
            self.tracked_cars   = {}
            self.next_track_id  = 1
            self.frame_count    = 0
            self.BBOX_HEIGHT_TO_DISTANCE_K = 15.0
            self.detector       = detector
            if use_bytetrack:
                from bytetrack_ncnn import ByteTrackNCNN
                self.bytetracker = ByteTrackNCNN(
                    track_buffer=track_buffer,
                    high_conf_threshold=max(0.3, conf_threshold),
                    low_conf_threshold=0.1,
                    iou_threshold=0.3,
                )

    return _DummyTracker()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    width, height = args.resolution
    n_total = args.frames + args.warmup
    model_dir = os.path.abspath(args.model_dir)

    print(f"\n{'='*60}")
    print(f"  Vision Pipeline Benchmark")
    print(f"  Resolution : {width}×{height}")
    print(f"  Frames     : {args.frames} (+ {args.warmup} warmup)")
    print(f"  Model dir  : {model_dir}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------ #
    # 0. Check NCNN availability
    # ------------------------------------------------------------------ #
    print("--- Availability ---")
    ncnn_ok = False
    try:
        import ncnn  # noqa: F401
        print("  [OK] ncnn importable")
        ncnn_ok = True
    except ImportError:
        print("  [SKIP] ncnn not available — detection benchmarks will be skipped")

    param_path = os.path.join(model_dir, "model.ncnn.param")
    bin_path   = os.path.join(model_dir, "model.ncnn.bin")
    model_ok = os.path.isfile(param_path) and os.path.isfile(bin_path)
    if ncnn_ok and not model_ok:
        print(f"  [SKIP] Model files not found in {model_dir}")
        ncnn_ok = False
    elif ncnn_ok:
        print(f"  [OK] Model files found")

    # ------------------------------------------------------------------ #
    # 1. Load frames
    # ------------------------------------------------------------------ #
    print("\n--- Loading frames ---")
    frames = load_frames(args.photos_dir, width, height, n_total)

    # ------------------------------------------------------------------ #
    # 2. Generate mock LiDAR batches
    # ------------------------------------------------------------------ #
    rng = np.random.default_rng(0)
    # Realistic mock: mostly zeros (no detection), some distances 200–5000 mm
    lidar_batches = []
    for _ in range(n_total):
        data = np.zeros(360, dtype=np.float32)
        n_hits = int(rng.integers(0, 10))
        if n_hits:
            idxs = rng.integers(0, 360, n_hits)
            data[idxs] = rng.integers(200, 5000, n_hits).astype(np.float32)
        lidar_batches.append(data)

    # ------------------------------------------------------------------ #
    # 3. NCNN Detection benchmark
    # ------------------------------------------------------------------ #
    if not ncnn_ok:
        print("\n[SKIP] All detection / tracking benchmarks require NCNN.")
    else:
        # Load detector once
        print("\n--- Loading NCNN detector ---")
        try:
            from test_yolov8_ncnn import YoloV8NCNNDetector
            detector = YoloV8NCNNDetector(param_path, bin_path)
            detector.set_conf_threshold(args.conf)
            print(f"  [OK] Detector loaded")
        except Exception as e:
            print(f"  [FAIL] Could not load detector: {e}")
            sys.exit(1)

        # ---- 3a. Baseline: detection only ----
        print(f"\n--- Benchmark: Detection only ({args.frames} frames) ---")
        t_det = benchmark_detection(detector, frames, args.warmup)
        _print_header()
        _print_row("NCNN detect", t_det.stats())

        # ---- 3b. Tracking modes ----
        print(f"\n--- Benchmark: Detect + Track ({args.frames} frames per mode) ---")
        _print_header()

        for mode in ("iou", "centroid", "bytetrack"):
            try:
                t_d, t_t, t_tot = benchmark_tracker(
                    mode, detector, frames,
                    lidar_batches if not args.no_lidar else None,
                    args.warmup, args.conf
                )
                _print_row(f"{mode} (detect)", t_d.stats())
                _print_row(f"{mode} (track only)", t_t.stats(),
                           "overhead vs detect-only")
                _print_row(f"{mode} (total)", t_tot.stats())
                print()
            except Exception as e:
                print(f"  [{mode}] ERROR: {e}")
                import traceback
                traceback.print_exc()

        # ---- 3c. LiDAR fusion overhead ----
        if not args.no_lidar:
            print(f"--- Benchmark: LiDAR fusion step ({args.frames} frames) ---")
            _print_header()
            try:
                t_fus = benchmark_lidar_fusion(detector, frames,
                                                lidar_batches, args.warmup)
                _print_row("lidar fusion", t_fus.stats(),
                           "per frame, all detected bboxes")
            except Exception as e:
                print(f"  [lidar fusion] ERROR: {e}")

        # ---- 3d. Summary table ----
        print(f"\n{'='*60}")
        print("  Summary — tracking overhead vs. bare detection")
        print(f"  Bare detection mean: {t_det.stats()['mean']:.1f} ms  "
              f"({t_det.stats()['fps']:.1f} FPS)")
        print(f"{'='*60}\n")

        # Re-run to collect total times cleanly for comparison
        totals = {}
        for mode in ("iou", "centroid", "bytetrack"):
            try:
                _, _, t_tot = benchmark_tracker(
                    mode, detector, frames, None, args.warmup, args.conf
                )
                totals[mode] = t_tot.stats()
            except Exception:
                pass

        print(f"  {'Mode':<14} | {'Total ms':>10} | {'FPS':>7} | Overhead")
        print("  " + "-" * 44)
        det_mean = t_det.stats()["mean"]
        for mode, s in totals.items():
            overhead = s["mean"] - det_mean
            print(f"  {mode:<14} | {s['mean']:>10.1f} | {s['fps']:>7.1f} | "
                  f"+{overhead:.2f} ms tracking")

    print()


if __name__ == "__main__":
    # Add vision_code/ itself to sys.path so imports work from any CWD
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    # Also add code/ so algorithm.* imports work
    _code = os.path.abspath(os.path.join(_here, "..", "code"))
    if _code not in sys.path:
        sys.path.insert(0, _code)
    main()
