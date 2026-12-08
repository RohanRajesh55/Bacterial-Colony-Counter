"""YOLOv8 inference wrapper for bacterial colony detection."""

from collections import defaultdict
import logging
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class YOLOModel:
    """YOLOv8 inference wrapper for colony detection and per-class counting."""

    def __init__(
        self,
        model_path: str,
        class_names: list[str],
        conf_threshold: float = 0.4,
        img_size: int = 1024,
        device: str = "cpu",
    ):
        self.class_names = class_names
        self.conf_threshold = float(conf_threshold)
        self.img_size = int(img_size)
        self.device = device

        from ultralytics import YOLO

        t0 = time.perf_counter()
        self.model = YOLO(model_path)
        logger.info("YOLO loaded in %.2fs on %s", time.perf_counter() - t0, device)

    def predict(
        self,
        image: np.ndarray,
        draw_boxes: bool = True,
        conf_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run YOLOv8 inference on a BGR image and aggregate detections."""
        threshold = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        t_start = time.perf_counter()

        results = self.model(
            image,
            conf=threshold,
            imgsz=self.img_size,
            device=self.device,
            verbose=False,
        )
        logger.info("YOLO inference took %.2fms", (time.perf_counter() - t_start) * 1000.0)

        detections: List[Dict[str, Any]] = []
        confidences_by_class: Dict[str, List[float]] = defaultdict(list)

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_idx = int(boxes.cls[i].cpu().numpy())

                cls_name = (
                    self.class_names[cls_idx]
                    if 0 <= cls_idx < len(self.class_names)
                    else "Unknown"
                )
                confidences_by_class[cls_name].append(conf)

                detections.append(
                    {
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "confidence": conf,
                        "class_idx": cls_idx,
                        "class_name": cls_name,
                    }
                )

        return self._format_result(detections, confidences_by_class, image, draw_boxes)

    def _format_result(
        self,
        detections: List[Dict[str, Any]],
        confidences_by_class: Dict[str, List[float]],
        image: np.ndarray,
        draw_boxes: bool,
    ) -> Dict[str, Any]:
        class_counts: Dict[str, Dict[str, Any]] = {}
        for cls_name in self.class_names:
            confs = confidences_by_class.get(cls_name, [])
            class_counts[cls_name] = {
                "count": len(confs),
                "avg_confidence": float(sum(confs) / len(confs)) if confs else 0.0,
            }

        result: Dict[str, Any] = {
            "total_count": len(detections),
            "class_counts": class_counts,
            "detections": detections,
        }

        if draw_boxes:
            result["annotated_image"] = self._draw_boxes(image.copy(), detections)

        return result

    def _draw_boxes(self, image: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = [int(c) for c in det["bbox"]]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        return image

    def warmup(self) -> None:
        """Warm up YOLO engine on a small dummy frame."""
        dummy = np.zeros((min(self.img_size, 640), min(self.img_size, 640), 3), dtype=np.uint8)
        self.model(dummy, conf=self.conf_threshold, imgsz=self.img_size, device=self.device, verbose=False)
