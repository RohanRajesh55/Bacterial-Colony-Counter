"""
Deterministic classical computer-vision CFU counter and dataset label validators.

Provides a zero-weight, offline OpenCV baseline for counting bacterial colonies
inside a detected petri dish using adaptive background correction and connected
components / distance-transform peak separation, alongside deterministic YOLO
annotation validation utilities.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.detector import PetriDishDetector
from core.preprocessing import ensure_bgr_uint8

DEFAULT_CLASSES: tuple[str, ...] = (
    "B.subtilis",
    "C.albicans",
    "Contamination",
    "Defect",
    "E.coli",
    "P.aeruginosa",
    "S.aureus",
)


@dataclass(frozen=True)
class ColonyDetection:
    """Single detected colony bounding box and morphometric attributes."""

    x: int
    y: int
    w: int
    h: int
    area: float
    circularity: float
    confidence: float
    label: str = "Colony"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ClassicalColonyCounter:
    """
    Deterministic, weight-free OpenCV CFU counter for petri dish plates.

    Steps:
    1. Isolate petri dish region (with slight inward rim erosion to skip plastic glare).
    2. Extract LAB L-channel and apply morphological Top-Hat / Black-Hat filtering.
    3. Estimate sparse colony signal SNR over background noise MAD.
    4. Threshold with Otsu + area/circularity filtering and watershed peak splitting.
    """

    def __init__(
        self,
        min_area: int = 12,
        max_area: int = 12000,
        min_circularity: float = 0.35,
        rim_inset_ratio: float = 0.92,
        tophat_kernel_size: int = 31,
        contrast_threshold: float = 12.0,
    ):
        self.min_area = int(min_area)
        self.max_area = int(max_area)
        self.min_circularity = float(min_circularity)
        self.rim_inset_ratio = float(rim_inset_ratio)
        self.tophat_kernel_size = int(tophat_kernel_size) | 1
        self.contrast_threshold = float(contrast_threshold)
        self.detector = PetriDishDetector(padding_ratio=0.0)

    def count(
        self, image: np.ndarray, draw_boxes: bool = False
    ) -> dict[str, Any]:
        """Count colonies in a BGR image and return detections plus optional visualization."""
        bgr = ensure_bgr_uint8(image)
        h, w = bgr.shape[:2]

        dish_info = self.detector.detect(bgr)
        mask = dish_info["mask"]
        if dish_info["detected"]:
            erode_px = max(5, int(min(h, w) * (1.0 - self.rim_inset_ratio) * 0.5))
            kernel_rim = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1)
            )
            inner_mask = cv2.erode(mask, kernel_rim)
            if np.any(inner_mask):
                mask = inner_mask

        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_chan = lab[:, :, 0]
        blurred = cv2.GaussianBlur(l_chan, (5, 5), 0)

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.tophat_kernel_size, self.tophat_kernel_size)
        )
        bright_resp = cv2.morphologyEx(blurred, cv2.MORPH_TOPHAT, kernel)
        dark_resp = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, kernel)

        valid_mask = mask > 0
        if not np.any(valid_mask):
            valid_mask = np.ones((h, w), dtype=bool)

        bright_vals = bright_resp[valid_mask]
        dark_vals = dark_resp[valid_mask]

        # Compare high-quantile morphological responses so sparse plates (1-15 colonies) are captured
        bright_peak = float(np.percentile(bright_vals, 99.8))
        dark_peak = float(np.percentile(dark_vals, 99.8))
        bright_bg = float(np.median(bright_vals))
        dark_bg = float(np.median(dark_vals))

        if (bright_peak - bright_bg) >= (dark_peak - dark_bg):
            response = bright_resp
            resp_vals = bright_vals
            peak_contrast = bright_peak - bright_bg
        else:
            response = dark_resp
            resp_vals = dark_vals
            peak_contrast = dark_peak - dark_bg

        # Measure background noise floor inside the dish via MAD of morphological response
        bg_median = float(np.median(resp_vals))
        bg_mad = float(np.median(np.abs(resp_vals.astype(np.float32) - bg_median)))

        # Reject high-entropy random noise frames or plates with no significant signal above noise
        is_unstructured_noise = (not dish_info["detected"] or dish_info["confidence"] < 0.70) and (
            bg_mad > 10.0
        )
        effective_floor = max(self.contrast_threshold, bg_median + 6.0 * max(bg_mad, 1.0))

        if is_unstructured_noise or peak_contrast < effective_floor:
            annotated = bgr.copy() if draw_boxes else None
            return {
                "total_count": 0,
                "detections": [],
                "dish_detected": bool(dish_info["detected"]),
                "dish_method": dish_info["method"],
                "dish_confidence": float(dish_info["confidence"]),
                "annotated_image": annotated,
            }

        response = cv2.bitwise_and(response, response, mask=mask)
        otsu_thresh, _ = cv2.threshold(
            resp_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        thresh_val = max(float(otsu_thresh), effective_floor * 0.75)
        binary = np.where(response >= thresh_val, np.uint8(255), np.uint8(0))
        binary = cv2.bitwise_and(binary, binary, mask=mask)

        clean_kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, clean_kernel, iterations=1)

        detections = self._extract_colonies(binary, response)
        annotated = None
        if draw_boxes:
            annotated = bgr.copy()
            if dish_info["detected"]:
                self.detector.draw_dish_outline(
                    annotated, dish_info, color=(255, 180, 0), thickness=2
                )
            for det in detections:
                cv2.rectangle(
                    annotated, (det.x, det.y), (det.x + det.w, det.y + det.h), (0, 255, 0), 2
                )

        return {
            "total_count": len(detections),
            "detections": [d.to_dict() for d in detections],
            "dish_detected": bool(dish_info["detected"]),
            "dish_method": dish_info["method"],
            "dish_confidence": float(dish_info["confidence"]),
            "annotated_image": annotated,
        }

    def _extract_colonies(
        self, binary: np.ndarray, response: np.ndarray
    ) -> list[ColonyDetection]:
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[ColonyDetection] = []
        resp_max = max(float(np.max(response)) if response.size else 1.0, 1.0)

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area or area > self.max_area:
                continue

            perimeter = float(cv2.arcLength(contour, True))
            if perimeter <= 0:
                continue
            circularity = float(min(1.0, (4.0 * np.pi * area) / (perimeter * perimeter)))

            x, y, bw, bh = cv2.boundingRect(contour)
            if min(bw, bh) < 3:
                continue
            aspect = min(bw, bh) / max(bw, bh) if max(bw, bh) > 0 else 0.0

            if area > self.min_area * 6 and (circularity < 0.72 or aspect < 0.72):
                sub_dets = self._split_merged_blob(binary, response, contour, resp_max)
                if len(sub_dets) > 1:
                    detections.extend(sub_dets)
                    continue

            if circularity < self.min_circularity:
                continue

            roi = response[y : y + bh, x : x + bw]
            conf = float(min(1.0, max(0.1, float(np.max(roi)) / resp_max))) if roi.size else 0.5
            detections.append(
                ColonyDetection(
                    x=int(x),
                    y=int(y),
                    w=int(bw),
                    h=int(bh),
                    area=round(area, 2),
                    circularity=round(circularity, 3),
                    confidence=round(conf, 3),
                )
            )

        detections.sort(key=lambda d: (d.y, d.x))
        return detections

    def _split_merged_blob(
        self,
        binary: np.ndarray,
        response: np.ndarray,
        contour: np.ndarray,
        resp_max: float,
    ) -> list[ColonyDetection]:
        x, y, bw, bh = cv2.boundingRect(contour)
        pad = 2
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(binary.shape[1], x + bw + pad)
        y1 = min(binary.shape[0], y + bh + pad)

        blob_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        shifted = contour - np.array([[x0, y0]])
        cv2.drawContours(blob_mask, [shifted], -1, 255, -1)

        dist = cv2.distanceTransform(blob_mask, cv2.DIST_L2, 5)
        max_dist = float(np.max(dist)) if dist.size else 0.0
        if max_dist <= 0.0:
            return []

        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(dist, kernel)
        peaks = (dist == dilated) & (dist >= max(2.0, 0.45 * max_dist))
        num_labels, labels, _, _ = cv2.connectedComponentsWithStats(
            peaks.astype(np.uint8) * 255
        )
        if num_labels <= 2:
            return []

        sure_fg = (labels > 0).astype(np.uint8) * 255
        unknown = cv2.subtract(blob_mask, sure_fg)
        markers = labels.astype(np.int32) + 1
        markers[unknown == 255] = 0

        blob_bgr = cv2.cvtColor(blob_mask, cv2.COLOR_GRAY2BGR)
        ws = cv2.watershed(blob_bgr, markers)

        split_dets: list[ColonyDetection] = []
        for label_id in range(2, num_labels + 1):
            region = (ws == label_id).astype(np.uint8) * 255
            area = float(np.count_nonzero(region))
            if area < self.min_area:
                continue
            ys, xs = np.where(region > 0)
            rx, ry = int(xs.min()) + x0, int(ys.min()) + y0
            rw, rh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
            roi = response[ry : ry + rh, rx : rx + rw]
            conf = float(min(1.0, max(0.1, float(np.max(roi)) / resp_max))) if roi.size else 0.5
            split_dets.append(
                ColonyDetection(
                    x=rx,
                    y=ry,
                    w=rw,
                    h=rh,
                    area=round(area, 2),
                    circularity=0.8,
                    confidence=round(conf, 3),
                )
            )
        return split_dets


def validate_yolo_labels(
    label_path: str | Path, num_classes: int = len(DEFAULT_CLASSES)
) -> dict[str, Any]:
    """Validate a YOLO-format label file (.txt) for class bounds and normalized coordinates."""
    path = Path(label_path)
    if not path.is_file():
        return {"valid": False, "path": str(path), "line_count": 0, "errors": ["File not found"]}

    errors: list[str] = []
    line_count = 0
    class_counts: dict[int, int] = {}

    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        line_count += 1
        parts = stripped.split()
        if len(parts) != 5:
            errors.append(f"Line {lineno}: expected 5 fields, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            xc, yc, bw, bh = (float(v) for v in parts[1:])
        except ValueError:
            errors.append(f"Line {lineno}: non-numeric token")
            continue

        if not (0 <= cls_id < num_classes):
            errors.append(f"Line {lineno}: class_id {cls_id} out of range [0, {num_classes - 1}]")
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            errors.append(f"Line {lineno}: center ({xc}, {yc}) out of [0, 1]")
        if not (0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            errors.append(f"Line {lineno}: size ({bw}, {bh}) must be in (0, 1]")

        class_counts[cls_id] = class_counts.get(cls_id, 0) + 1

    return {
        "valid": len(errors) == 0,
        "path": str(path),
        "line_count": line_count,
        "class_counts": class_counts,
        "errors": errors,
    }
