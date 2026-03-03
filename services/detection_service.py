"""
Object Detection Service — RF-DETR (Roboflow, 2025)
State-of-the-art real-time transformer-based object detection.

Uses DINOv2 vision transformer backbone + deformable attention decoder.
No NMS needed (end-to-end), better small-object detection than YOLO.
Apache 2.0 license.

Replaces the original YOLOv8 ONNX approach from the C# app.
"""
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    from rfdetr import RFDETRBase, RFDETRLarge
except ImportError:
    RFDETRBase = None
    RFDETRLarge = None

try:
    import supervision as sv
except ImportError:
    sv = None


COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


@dataclass
class DetectionResult:
    label: str = ""
    confidence: float = 0.0
    box: Tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h


class ObjectDetectionService:
    def __init__(self):
        self._model = None
        self.is_initialized = False
        self._model_size = "base"  # "base" or "large"

    def initialize(self, model_size: str = "base"):
        """
        Load the RF-DETR model. Pre-trained on COCO.
        - 'base': RF-DETR-B — fast, good accuracy (~55 mAP)
        - 'large': RF-DETR-L — highest accuracy (~56.2 mAP), slower
        """
        if RFDETRBase is None:
            raise RuntimeError(
                "rfdetr not installed. Run: pip install rfdetr"
            )

        self._model_size = model_size
        print(f"[Detection] Loading RF-DETR ({model_size})...")

        if model_size == "large":
            self._model = RFDETRLarge()
        else:
            self._model = RFDETRBase()

        self.is_initialized = True
        print(f"[Detection] RF-DETR ({model_size}) loaded — COCO pre-trained")

    def detect(
        self, image: np.ndarray, confidence_threshold: float = 0.5
    ) -> List[DetectionResult]:
        """
        Run RF-DETR detection on a BGR image (numpy array).
        Returns list of DetectionResult with labels, confidence, and bounding boxes.
        """
        if not self.is_initialized or self._model is None:
            return []
        if image is None or image.size == 0:
            return []

        try:
            # RF-DETR expects a PIL image or numpy array (RGB)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Run inference — returns supervision.Detections object
            detections = self._model.predict(rgb, threshold=confidence_threshold)

            results: List[DetectionResult] = []

            if detections is None:
                return results

            # Extract from supervision.Detections format
            # detections.xyxy: (N, 4) array of [x1, y1, x2, y2]
            # detections.confidence: (N,) array of confidence scores
            # detections.class_id: (N,) array of class IDs
            boxes = detections.xyxy if hasattr(detections, "xyxy") else []
            confs = detections.confidence if hasattr(detections, "confidence") else []
            class_ids = detections.class_id if hasattr(detections, "class_id") else []

            if boxes is None or len(boxes) == 0:
                return results

            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes[i]
                conf = float(confs[i]) if confs is not None and i < len(confs) else 0.0
                cls_id = int(class_ids[i]) if class_ids is not None and i < len(class_ids) else -1

                label = COCO_LABELS[cls_id] if 0 <= cls_id < len(COCO_LABELS) else f"class_{cls_id}"

                # Convert from xyxy to xywh
                x = int(x1)
                y = int(y1)
                w = int(x2 - x1)
                h = int(y2 - y1)

                results.append(DetectionResult(
                    label=label,
                    confidence=conf,
                    box=(x, y, w, h),
                ))

            return results

        except Exception as ex:
            print(f"[Detection] Error: {ex}")
            return []
