#!/usr/bin/env python3
"""
Enhanced diagnostic test for car_tracker.py - DUAL BACKEND (NCNN + PyTorch)
Validates both NCNN and PyTorch detection paths with full comparison
"""

import cv2
import numpy as np
import os
import sys
import time
from pathlib import Path
from vision_utils import load_image


class DiagnosticTest:
    """Comprehensive diagnostic suite for car tracker - supports NCNN and PyTorch"""
    
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.warnings = 0
        self.results = []
        self.ncnn_available = False
        self.pytorch_available = False
    
    def print_header(self, text):
        """Print formatted section header"""
        print(f"\n{'=' * 70}")
        print(f"{text:^70}")
        print(f"{'=' * 70}")
    
    def test_pass(self, message):
        """Log passing test"""
        self.passed += 1
        print(f"   [PASS] {message}")
    
    def test_fail(self, message):
        """Log failing test"""
        self.failed += 1
        print(f"   [FAIL] {message}")
    
    def test_warn(self, message):
        """Log warning"""
        self.warnings += 1
        print(f"   [WARN] {message}")
    
    def run_all(self):
        """Execute all diagnostic tests"""
        self.print_header("CAR TRACKER DIAGNOSTIC TEST SUITE (DUAL BACKEND)")
        
        self.test_environment()
        self.test_image_files()
        self.test_model_files()
        self.test_dependencies()
        
        # Test both backends
        self.test_ncnn_infrastructure()
        self.test_pytorch_detection()
        self.test_ncnn_detection()
        
        # Test CarTracker with both backends
        self.test_car_tracker_ncnn()
        self.test_car_tracker_pytorch()
        
        # Performance comparison
        self.test_performance_comparison()
        
        self.print_summary()
    
    def test_environment(self):
        """Test Python environment"""
        self.print_header("1. ENVIRONMENT CHECKS")
        
        print(f"   Python version: {sys.version.split()[0]}")
        self.test_pass(f"Python executable: {sys.executable}")
        
        print(f"   Current directory: {os.getcwd()}")
        self.test_pass("Working directory accessible")
    
    def test_image_files(self):
        """Test if image files exist"""
        self.print_header("2. IMAGE FILES")
        
        test_image = "photos/18.jpg"
        print(f"   Looking for: {test_image}")
        
        if os.path.exists(test_image):
            img = load_image(test_image)
            if img is not None:
                self.test_pass(f"Image found and readable (oriented)")
                self.test_pass(f"Image shape: {img.shape} (H×W×C)")
                self.test_pass(f"Image dtype: {img.dtype}")
            else:
                self.test_fail(f"Image exists but cannot be read (may be corrupted)")
        else:
            self.test_fail(f"Test image not found at {test_image}")
            self.test_warn(f"Create directory 'photos/' and add test images")
    
    def test_model_files(self):
        """Test model file availability"""
        self.print_header("3. MODEL FILES")
        
        # NCNN model
        ncnn_path = "./nn/yolov8n_ncnn_model"
        
        ncnn_param = f"{ncnn_path}/model.ncnn.param"
        ncnn_bin = f"{ncnn_path}/model.ncnn.bin"
        
        print(f"   NCNN Model Directory: {ncnn_path}")
        if os.path.exists(ncnn_param):
            size_param = os.path.getsize(ncnn_param)
            self.test_pass(f"model.ncnn.param found ({size_param:,} bytes)")
            self.ncnn_available = True
        else:
            self.test_fail(f"model.ncnn.param NOT found")
        
        if os.path.exists(ncnn_bin):
            size_bin = os.path.getsize(ncnn_bin)
            self.test_pass(f"model.ncnn.bin found ({size_bin:,} bytes)")
            if self.ncnn_available:
                self.ncnn_available = True
        else:
            self.test_fail(f"model.ncnn.bin NOT found")
            self.ncnn_available = False
        
        # PyTorch model
        pytorch_model = "yolov8n.pt"
        print(f"\n   PyTorch Model: {pytorch_model}")
        if os.path.exists(pytorch_model):
            size_pt = os.path.getsize(pytorch_model)
            self.test_pass(f"{pytorch_model} found ({size_pt:,} bytes)")
            self.pytorch_available = True
        else:
            self.test_warn(f"{pytorch_model} not found (will download on first use)")
            self.pytorch_available = False
    
    def test_dependencies(self):
        """Test Python dependencies"""
        self.print_header("4. PYTHON DEPENDENCIES")
        
        dependencies = {
            'cv2': 'OpenCV',
            'numpy': 'NumPy',
            'ultralytics': 'YOLOv8',
        }
        
        for module, name in dependencies.items():
            try:
                __import__(module)
                mod = sys.modules[module]
                version = getattr(mod, '__version__', 'unknown')
                self.test_pass(f"{name} ({module}): {version}")
            except ImportError:
                self.test_fail(f"{name} ({module}) not installed")
                self.test_warn(f"Install with: pip install {module}")
    
    def test_ncnn_infrastructure(self):
        """Test NCNN infrastructure and dependencies"""
        self.print_header("5. NCNN INFRASTRUCTURE")
        
        print(f"   NCNN Model Available: {'Yes' if self.ncnn_available else 'No'}")
        
        if not self.ncnn_available:
            self.test_warn("NCNN model files not found, skipping NCNN tests")
            return
        
        # Test test_yolov8_ncnn import
        print(f"\n   Checking NCNN detector module...")
        try:
            from test_yolov8_ncnn import YoloV8NCNNDetector
            self.test_pass("YoloV8NCNNDetector import successful")
            
            # Try to instantiate
            print(f"   Initializing YoloV8NCNNDetector...")
            detector = YoloV8NCNNDetector(
                "nn/yolov8n_ncnn_model/model.ncnn.param",
                "nn/yolov8n_ncnn_model/model.ncnn.bin"
            )
            self.test_pass("YoloV8NCNNDetector instantiated successfully")
            
            # Set confidence
            detector.set_conf_threshold(0.25)
            self.test_pass("Confidence threshold set successfully")
            
        except ImportError as e:
            self.test_fail(f"Cannot import YoloV8NCNNDetector: {e}")
            self.test_warn("Make sure test_yolov8_ncnn.py is in the current directory")
            self.ncnn_available = False
        except Exception as e:
            self.test_fail(f"NCNN initialization failed: {e}")
            self.test_warn(f"Error details: {e}")
            self.ncnn_available = False
            import traceback
            traceback.print_exc()
    
    def test_pytorch_detection(self):
        """Test YOLOv8 detection directly"""
        self.print_header("6. PYTORCH DETECTION TEST")
        
        test_image = "photos/18.jpg"
        
        if not os.path.exists(test_image):
            self.test_warn("Test image not found, skipping detection test")
            return
        
        if not self.pytorch_available:
            self.test_warn("PyTorch model not available, skipping PyTorch test")
            return
        
        try:
            from ultralytics import YOLO
            self.test_pass("YOLOv8 import successful")
            
            img = load_image(test_image)
            print(f"   Input shape: {img.shape}")
            
            print(f"\n   Loading YOLOv8n model (may download ~6MB)...")
            model = YOLO('yolov8n.pt')
            self.test_pass("Model loaded successfully")
            
            print(f"   Running detection...")
            results = model(img, conf=0.25, verbose=False)
            self.test_pass("Detection completed")
            
            if results[0].boxes is not None and len(results[0].boxes) > 0:
                total_detections = len(results[0].boxes)
                self.test_pass(f"Detected {total_detections} objects total")
                
                boxes = results[0].boxes
                classes = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                
                # Check for vehicles (COCO class IDs)
                vehicle_class_ids = [2, 3, 5, 7]
                vehicle_mask = np.isin(classes, vehicle_class_ids)
                num_vehicles = vehicle_mask.sum()
                
                self.test_pass(f"Detected {num_vehicles} vehicles")
                
                if num_vehicles > 0:
                    print(f"\n   Vehicle detections:")
                    for i, (cls_id, conf) in enumerate(zip(classes, confs)):
                        class_name = model.names[cls_id]
                        if cls_id in vehicle_class_ids:
                            print(f"      - {class_name}: confidence={conf:.3f}")
            else:
                self.test_fail("No objects detected in test image")
                self.test_warn("This may indicate: wrong image, poor lighting, or detection settings")
        
        except Exception as e:
            self.test_fail(f"PyTorch detection test failed: {e}")
            import traceback
            traceback.print_exc()
    
    def test_ncnn_detection(self):
        """Test NCNN detection directly"""
        self.print_header("7. NCNN DETECTION TEST")
        
        test_image = "photos/18.jpg"
        
        if not os.path.exists(test_image):
            self.test_warn("Test image not found, skipping NCNN detection test")
            return
        
        if not self.ncnn_available:
            self.test_warn("NCNN not available (model files or dependencies missing)")
            return
        
        try:
            from test_yolov8_ncnn import YoloV8NCNNDetector
            
            img = load_image(test_image)
            print(f"   Input shape: {img.shape}")
            
            print(f"\n   Initializing NCNN detector...")
            detector = YoloV8NCNNDetector(
                "nn/yolov8n_ncnn_model/model.ncnn.param",
                "nn/yolov8n_ncnn_model/model.ncnn.bin"
            )
            detector.set_conf_threshold(0.25)
            self.test_pass("NCNN detector initialized")
            
            print(f"   Running NCNN detection...")
            detections = detector.detect_image(img)
            self.test_pass(f"Detection completed, found {len(detections)} objects")
            
            if len(detections) > 0:
                vehicle_class_ids = [2, 3, 5, 7]
                vehicles = [d for d in detections 
                           if d.get('class_id', -1) in vehicle_class_ids]
                
                self.test_pass(f"Detected {len(vehicles)} vehicles")
                
                if len(vehicles) > 0:
                    print(f"\n   Vehicle detections:")
                    for v in vehicles[:10]:  # Show first 10
                        conf = v.get('confidence', 0)
                        class_id = v.get('class_id', -1)
                        print(f"      - Class {class_id}: confidence={conf:.3f}")
            else:
                self.test_warn("NCNN detected no objects")
        
        except Exception as e:
            self.test_fail(f"NCNN detection test failed: {e}")
            import traceback
            traceback.print_exc()
    
    def test_car_tracker_ncnn(self):
        """Test CarTracker with NCNN backend"""
        self.print_header("8. CAR TRACKER - NCNN BACKEND")
        
        test_image = "photos/18.jpg"
        
        if not os.path.exists(test_image):
            self.test_warn("Test image not found, skipping NCNN tracker test")
            return
        
        if not self.ncnn_available:
            self.test_warn("NCNN not available, skipping NCNN tracker test")
            return
        
        try:
            from car_tracker import CarTracker
            
            img = load_image(test_image)
            img = cv2.resize(img, (640, 360))
            self.test_pass(f"Image preprocessed to: {img.shape}")
            
            print(f"\n   Initializing CarTracker with NCNN...")
            tracker = CarTracker(
                model_path='nn/yolov8n_ncnn_model',
                use_ncnn=True,
                camera_fov=120.0,
                conf_threshold=0.25
            )
            self.test_pass("CarTracker initialized (NCNN)")
            
            print(f"   Running detection_and_track()...")
            lidar_data = np.random.randint(500, 3000, 360)
            
            start_time = time.time()
            tracked_cars = tracker.detect_and_track(img, lidar_data)
            elapsed = time.time() - start_time
            
            self.test_pass(f"Detection completed in {elapsed:.3f}s, found {len(tracked_cars)} cars")
            
            if len(tracked_cars) > 0:
                self.test_pass("[PASS] NCNN Tracking is working!")
                print(f"\n   Tracked cars:")
                for car in tracked_cars[:5]:  # Show first 5
                    dist_str = f"{car.distance:.2f}m" if car.distance else "N/A"
                    speed_str = f"{car.speed:.2f}m/s" if car.speed else "N/A"
                    print(f"      - ID {car.track_id}: conf={car.confidence:.2f}, "
                          f"dist={dist_str}, speed={speed_str}, pos={car.position}")
            else:
                self.test_warn("No cars tracked with NCNN")
            
            # Test visualization
            result = tracker.draw_tracking(img, tracked_cars)
            output_path = "car_tracker_ncnn_result.jpg"
            cv2.imwrite(output_path, result)
            self.test_pass(f"Visualization saved to {output_path}")
            
        except Exception as e:
            self.test_fail(f"NCNN tracker test failed: {e}")
            import traceback
            traceback.print_exc()
    
    def test_car_tracker_pytorch(self):
        """Test CarTracker with PyTorch backend"""
        self.print_header("9. CAR TRACKER - PYTORCH BACKEND")
        
        test_image = "photos/18.jpg"
        
        if not os.path.exists(test_image):
            self.test_warn("Test image not found, skipping PyTorch tracker test")
            return
        
        if not self.pytorch_available:
            self.test_warn("PyTorch model not available, skipping PyTorch tracker test")
            return
        
        try:
            from car_tracker import CarTracker
            
            img = load_image(test_image)
            img = cv2.resize(img, (640, 360))
            self.test_pass(f"Image preprocessed to: {img.shape}")
            
            print(f"\n   Initializing CarTracker with PyTorch...")
            tracker = CarTracker(
                model_path='yolov8n.pt',
                use_ncnn=False,
                camera_fov=120.0,
                conf_threshold=0.25
            )
            self.test_pass("CarTracker initialized (PyTorch)")
            
            print(f"   Running detection_and_track()...")
            lidar_data = np.random.randint(500, 3000, 360)
            
            start_time = time.time()
            tracked_cars = tracker.detect_and_track(img, lidar_data)
            elapsed = time.time() - start_time
            
            self.test_pass(f"Detection completed in {elapsed:.3f}s, found {len(tracked_cars)} cars")
            
            if len(tracked_cars) > 0:
                self.test_pass("[PASS] PyTorch Tracking is working!")
                print(f"\n   Tracked cars:")
                for car in tracked_cars[:5]:  # Show first 5
                    dist_str = f"{car.distance:.2f}m" if car.distance else "N/A"
                    speed_str = f"{car.speed:.2f}m/s" if car.speed else "N/A"
                    print(f"      - ID {car.track_id}: conf={car.confidence:.2f}, "
                          f"dist={dist_str}, speed={speed_str}, pos={car.position}")
            else:
                self.test_warn("No cars tracked with PyTorch")
            
            # Test visualization
            result = tracker.draw_tracking(img, tracked_cars)
            output_path = "car_tracker_pytorch_result.jpg"
            cv2.imwrite(output_path, result)
            self.test_pass(f"Visualization saved to {output_path}")
            
        except Exception as e:
            self.test_fail(f"PyTorch tracker test failed: {e}")
            import traceback
            traceback.print_exc()
    
    def test_performance_comparison(self):
        """Compare performance between NCNN and PyTorch"""
        self.print_header("10. PERFORMANCE COMPARISON")
        
        test_image = "photos/18.jpg"
        
        if not os.path.exists(test_image):
            self.test_warn("Test image not found, skipping performance test")
            return
        
        img = load_image(test_image)
        img = cv2.resize(img, (640, 360))
        lidar_data = np.random.randint(500, 3000, 360)
        
        results = {}
        
        # Test NCNN
        if self.ncnn_available:
            try:
                from car_tracker import CarTracker
                tracker = CarTracker(model_path='nn/yolov8n_ncnn_model', use_ncnn=True)
                
                times = []
                for _ in range(3):
                    start = time.time()
                    tracker.detect_and_track(img, lidar_data)
                    times.append(time.time() - start)
                
                avg_time = np.mean(times[1:])  # Skip first run
                results['NCNN'] = avg_time
                self.test_pass(f"NCNN avg time: {avg_time*1000:.1f}ms (over 2 runs)")
            except Exception as e:
                self.test_warn(f"Could not benchmark NCNN: {e}")
        
        # Test PyTorch
        if self.pytorch_available:
            try:
                from car_tracker import CarTracker
                tracker = CarTracker(model_path='yolov8n.pt', use_ncnn=False)
                
                times = []
                for _ in range(3):
                    start = time.time()
                    tracker.detect_and_track(img, lidar_data)
                    times.append(time.time() - start)
                
                avg_time = np.mean(times[1:])  # Skip first run
                results['PyTorch'] = avg_time
                self.test_pass(f"PyTorch avg time: {avg_time*1000:.1f}ms (over 2 runs)")
            except Exception as e:
                self.test_warn(f"Could not benchmark PyTorch: {e}")
        
        # Compare
        if len(results) == 2:
            ncnn_time = results['NCNN']
            pt_time = results['PyTorch']
            speedup = pt_time / ncnn_time
            faster = 'NCNN' if ncnn_time < pt_time else 'PyTorch'
            self.test_pass(f"Faster backend: {faster} ({speedup:.1f}x)")
            print(f"\n   Summary:")
            print(f"      NCNN:    {ncnn_time*1000:.1f}ms")
            print(f"      PyTorch: {pt_time*1000:.1f}ms")
            print(f"      Speedup: {speedup:.1f}x")
    
    def print_summary(self):
        """Print test summary"""
        self.print_header("TEST SUMMARY")
        
        total = self.passed + self.failed
        print(f"\n   ✓ Passed: {self.passed}")
        print(f"   ✗ Failed: {self.failed}")
        print(f"   ⚠ Warnings: {self.warnings}")
        print(f"\n   Total tests: {total}")
        
        print(f"\n   Backend Status:")
        print(f"      NCNN:    {'[PASS] Available' if self.ncnn_available else '[FAIL] Not available'}")
        print(f"      PyTorch: {'[PASS] Available' if self.pytorch_available else '[FAIL] Not available'}")
        
        if self.failed == 0 and (self.ncnn_available or self.pytorch_available):
            print(f"\n   [SUCCESS] All tests passed! Car tracker is ready to use.")
        else:
            print(f"\n   [WARN] Review errors above and ensure model files are present.")
        
        print(f"\n{'=' * 70}\n")


def main():
    """Run diagnostic suite"""
    diagnostic = DiagnosticTest()
    diagnostic.run_all()
    
    # Exit with error code if tests failed
    sys.exit(0 if diagnostic.failed == 0 else 1)


if __name__ == "__main__":
    main()