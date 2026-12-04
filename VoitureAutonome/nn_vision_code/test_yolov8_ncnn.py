#!/usr/bin/env python3
"""
YOLOv8 NCNN Detector Test Script
Updated to handle upside-down input images for a specific scale car.
Optimized for understanding the output on Raspberry Pi.
"""

import cv2
import numpy as np
import ncnn
from typing import List, Tuple, Optional
import os


class YoloV8NCNNDetector:
    """
    YOLOv8 NCNN detector for fast inference on Raspberry Pi
    Also compatible with YOLOv5 NCNN models
    """

    def __init__(self, param_path: str, bin_path: str, input_size: Tuple[int, int] = (640, 640)):
        """
        Initialize YOLOv8 NCNN model

        Args:
            param_path: Path to .param file
            bin_path: Path to .bin file
            input_size: Model input size (width, height)
        """
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False # Not usually enabled on Pi natively without setup
        self.net.opt.num_threads = 4
        self.net.opt.use_fp16_arithmetic = True
        self.net.opt.use_fp16_storage = True
        self.net.opt.use_fp16_packed = True

        # Load model
        ret_param = self.net.load_param(param_path)
        ret_model = self.net.load_model(bin_path)

        if ret_param != 0 or ret_model != 0:
            raise RuntimeError(f"Failed to load NCNN model from {param_path}")

        self.input_width, self.input_height = input_size
        self.mean_vals = [0, 0, 0]
        self.norm_vals = [1/255.0, 1/255.0, 1/255.0]

        # Detection parameters
        self.conf_threshold = 0.25
        self.nms_threshold = 0.45
        self.class_names = self._get_coco_classes()

        # Vehicle class IDs (COCO dataset)
        # 2=car, 3=motorcycle, 5=bus, 7=truck
        self.vehicle_class_ids = [2, 3, 5, 7]

        print(f"[PASS] YOLOv8 NCNN model loaded: {param_path}")

    def _get_coco_classes(self) -> List[str]:
        """Get COCO class names"""
        return [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
            "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
            "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
            "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
            "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
            "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
            "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
        ]

    def set_conf_threshold(self, threshold: float):
        """Set confidence threshold"""
        self.conf_threshold = threshold

    def set_nms_threshold(self, threshold: float):
        """Set NMS threshold"""
        self.nms_threshold = threshold

    def detect_image(self, img: np.ndarray, filter_vehicles_only: bool = True,
                     min_aspect_ratio: float = 0.5, max_aspect_ratio: float = 3.5,
                     horizon_y_ratio: float = 0.2) -> List[dict]:
        """
        Run object detection on an image

        Args:
            img: Input image (BGR format)
            filter_vehicles_only: If True, only return vehicle detections
            min_aspect_ratio: Minimum bounding box width/height ratio (e.g. 0.5)
            max_aspect_ratio: Maximum bounding box width/height ratio (e.g. 3.5)
            horizon_y_ratio: Ignore detections where the box center y is above this ratio of the image height (0.0 to 1.0)

        Returns:
            List of detections: [{'box': (x, y, w, h), 'confidence': float, 'class_id': int, 'class_name': str}]
        """
        img_height, img_width = img.shape[:2]

        # Preprocess
        img_resized = cv2.resize(img, (self.input_width, self.input_height))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

        # Create NCNN mat
        mat_in = ncnn.Mat.from_pixels(
            img_rgb,
            ncnn.Mat.PixelType.PIXEL_RGB,
            self.input_width,
            self.input_height
        )
        mat_in.substract_mean_normalize(self.mean_vals, self.norm_vals)

        # Inference
        ex = self.net.create_extractor()
        ex.input("in0", mat_in)

        out = ncnn.Mat()
        ret = ex.extract("out0", out)

        if ret != 0:
            print(f"Failed to extract output, return code: {ret}")
            return []

        # Parse detections with heuristic filtering
        detections = self._parse_output(out, img_width, img_height, filter_vehicles_only,
                                        min_aspect_ratio, max_aspect_ratio, horizon_y_ratio)

        # Apply NMS
        detections = self._apply_nms(detections)

        return detections

    def _parse_output(self, out: ncnn.Mat, img_width: int, img_height: int,
                      filter_vehicles: bool,
                      min_aspect_ratio: float, max_aspect_ratio: float,
                      horizon_y_ratio: float) -> List[dict]:
        """Parse NCNN output to detections"""
        boxes = []
        confidences = []
        class_ids = []

        if out.h <= 100:  # Transposed output
            row_cx = np.array(out.row(0))
            row_cy = np.array(out.row(1))
            row_w = np.array(out.row(2))
            row_h = np.array(out.row(3))

            if out.h == 84:  # YOLOv8 (anchor-free)
                # No objectness score, class scores start at row 4
                all_scores = np.zeros((80, out.w))
                for i in range(80):
                    all_scores[i] = np.array(out.row(i + 4))

                max_scores = np.max(all_scores, axis=0)
                max_class_ids = np.argmax(all_scores, axis=0)

                # Filter by confidence
                candidates = np.where(max_scores >= self.conf_threshold)[0]

                for i in candidates:
                    conf = float(max_scores[i])
                    cls_id = int(max_class_ids[i])

                    # Filter vehicles only
                    if filter_vehicles and cls_id not in self.vehicle_class_ids:
                        continue

                    cx, cy = row_cx[i], row_cy[i]
                    w, h = row_w[i], row_h[i]

                    # Scale to original image
                    x = (cx - w/2) / self.input_width * img_width
                    y = (cy - h/2) / self.input_height * img_height
                    w = w / self.input_width * img_width
                    h = h / self.input_height * img_height

                    boxes.append([int(x), int(y), int(w), int(h)])
                    confidences.append(conf)
                    class_ids.append(cls_id)

            elif out.h == 85:  # YOLOv5 (with objectness)
                obj_scores = np.array(out.row(4))
                candidates = np.where(obj_scores >= self.conf_threshold)[0]

                if len(candidates) > 0:
                    class_matrix = np.zeros((len(candidates), 80))
                    for c in range(80):
                        class_matrix[:, c] = np.array(out.row(c + 5))[candidates]

                    max_cls_scores = np.max(class_matrix, axis=1)
                    max_cls_ids = np.argmax(class_matrix, axis=1)

                    for k, idx in enumerate(candidates):
                        final_conf = float(obj_scores[idx] * max_cls_scores[k])
                        cls_id = int(max_cls_ids[k])

                        if final_conf < self.conf_threshold:
                            continue

                        # Filter vehicles only
                        if filter_vehicles and cls_id not in self.vehicle_class_ids:
                            continue

                        cx, cy = row_cx[idx], row_cy[idx]
                        w, h = row_w[idx], row_h[idx]

                        x = (cx - w/2) / self.input_width * img_width
                        y = (cy - h/2) / self.input_height * img_height
                        w = w / self.input_width * img_width
                        h = h / self.input_height * img_height

                        # --- Heuristic Filtering ---
                        # [REDUNDÂNCIA REMOVIDA AQUI: o bloco foi limpo e simplificado]
                        if w <= 0 or h <= 0:
                            continue
                        
                        aspect_ratio = w / h
                        if aspect_ratio < min_aspect_ratio or aspect_ratio > max_aspect_ratio:
                            continue
                            
                        # Ignore detections floating in the sky (y is 0 at top)
                        if (y + h/2) < img_height * horizon_y_ratio:
                            continue
                        # ----------------------------

                        boxes.append([int(x), int(y), int(w), int(h)])
                        confidences.append(final_conf)
                        class_ids.append(cls_id)

        # Build detection list
        detections = []
        for box, conf, cls_id in zip(boxes, confidences, class_ids):
            detections.append({
                'box': tuple(box),
                'confidence': conf,
                'class_id': cls_id,
                'class_name': self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"
            })

        return detections

    def _apply_nms(self, detections: List[dict]) -> List[dict]:
        """Apply Non-Maximum Suppression"""
        if len(detections) == 0:
            return []

        boxes = np.array([d['box'] for d in detections])
        confidences = np.array([d['confidence'] for d in detections])

        # Convert to [x1, y1, x2, y2] format for NMS
        boxes_nms = boxes.copy()
        boxes_nms[:, 2] = boxes[:, 0] + boxes[:, 2]  # x2 = x + w
        boxes_nms[:, 3] = boxes[:, 1] + boxes[:, 3]  # y2 = y + h

        # OpenCV NMS
        indices = cv2.dnn.NMSBoxes(
            boxes_nms.tolist(),
            confidences.tolist(),
            self.conf_threshold,
            self.nms_threshold
        )

        if len(indices) == 0:
            return []

        # Return filtered detections
        return [detections[i] for i in indices.flatten()]


# Test code (Modified to handle rotated images)
if __name__ == "__main__":
    import sys

    print("YOLOv8 NCNN Detector Test (with Rotation)")
    print("=" * 50)

    # Check if model files exist
    param_path = "nn/yolov8n_ncnn_model/model.ncnn.param"
    bin_path = "nn/yolov8n_ncnn_model/model.ncnn.bin"

    try:
        detector = YoloV8NCNNDetector(param_path, bin_path)
        print(f"[PASS] Detector initialized")
        print(f"  Confidence threshold: {detector.conf_threshold}")
        print(f"  NMS threshold: {detector.nms_threshold}")

        # Test with an image if available
        test_image = "photos/18.jpg"
        
        if os.path.exists(test_image):
            from vision_utils import load_image
            img_rotated = load_image(test_image)
            print(f"[PASS] Test image loaded and oriented: {img_rotated.shape}")

            # Rodar detecção com a imagem girada, mantendo parâmetros padrão
            detections = detector.detect_image(img_rotated)
            
            # (Opcional) Salvar imagem girada com detecções para verificar
            if len(detections) > 0:
                print(f"[PASS] Detected {len(detections)} vehicles!")
                for i, det in enumerate(detections[:5]):
                    print(f"  {i+1}. {det['class_name']}: {det['confidence']:.2f}")
                    
                # Desenhar e salvar (opcional, mas bom para debug)
                for det in detections:
                    box = det['box']
                    cv2.rectangle(img_rotated, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), (0, 255, 0), 3)
                    cv2.putText(img_rotated, f"{det['class_name']} {det['confidence']:.2f}", (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
                debug_path = "photos/detection_debug_rotated.jpg"
                cv2.imwrite(debug_path, img_rotated)
                print(f"[PASS] Debug image saved: {debug_path}")
            else:
                print(f"✗ Detected 0 vehicles after rotation.")

        else:
            print(f"\n⚠ Test image not found: {test_image}")

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)