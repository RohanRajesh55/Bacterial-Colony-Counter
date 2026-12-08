"""
Robust Petri Dish Detection Module.

Multi-technique cascading approach for detecting petri dishes across variable
camera distances and perspectives:
1. Edge-based contour detection with ellipse fitting
2. Adaptive Hough circles with multiple parameter attempts
3. Color-based segmentation fallback
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class PetriDishDetector:
    """Detect petri dish location, mask, and confidence score."""

    HIGH_CONFIDENCE_THRESHOLD = 0.85

    def __init__(self, padding_ratio: float = 0.02):
        if padding_ratio < -0.5 or padding_ratio > 0.5:
            raise ValueError("padding_ratio must be between -0.5 and 0.5")
        self.padding_ratio = float(padding_ratio)

    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """Detect petri dish using multi-technique cascade."""
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Input image must be a non-empty numpy.ndarray.")

        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        h, w = image.shape[:2]
        results: List[Dict[str, Any]] = []

        result = self._detect_via_contours(image)
        if result:
            results.append(result)
            if result["confidence"] >= self.HIGH_CONFIDENCE_THRESHOLD:
                return self._finalize_result(result, image)

        result = self._detect_via_hough(image)
        if result:
            results.append(result)
            if result["confidence"] >= self.HIGH_CONFIDENCE_THRESHOLD:
                return self._finalize_result(result, image)

        result = self._detect_via_color(image)
        if result:
            results.append(result)

        if results:
            best = max(results, key=lambda r: r["confidence"])
            return self._finalize_result(best, image)

        logger.warning("No petri dish detected by any method")
        return {
            "center": (w // 2, h // 2),
            "radius": min(w, h) // 2,
            "axes": None,
            "angle": 0.0,
            "mask": np.ones((h, w), dtype=np.uint8) * 255,
            "confidence": 0.0,
            "method": "none",
            "detected": False,
        }

    def _detect_via_contours(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)

            median_val = float(np.median(blurred))
            lower = int(max(0, 0.66 * median_val))
            upper = int(min(255, 1.33 * median_val))
            if upper <= lower:
                lower, upper = 30, 100
            edges = cv2.Canny(blurred, lower, upper)

            kernel = np.ones((3, 3), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=1)

            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return None

            min_area = (min(h, w) * 0.1) ** 2 * np.pi
            valid_contours = [c for c in contours if cv2.contourArea(c) > min_area]
            if not valid_contours:
                return None

            largest = max(valid_contours, key=cv2.contourArea)
            if len(largest) < 5:
                return None

            ellipse = cv2.fitEllipse(largest)
            center_f, axes, angle = ellipse
            center = (int(center_f[0]), int(center_f[1]))

            major, minor = max(axes), min(axes)
            if major <= 0:
                return None
            circularity = minor / major

            if circularity < 0.6:
                return None
            if not (0 < center[0] < w and 0 < center[1] < h):
                return None
            if major > max(h, w) * 0.95:
                return None

            hull = cv2.convexHull(largest)
            hull_area = cv2.contourArea(hull)
            contour_area = cv2.contourArea(largest)
            solidity = contour_area / hull_area if hull_area > 0 else 0.0
            confidence = float(min(circularity * 0.6 + solidity * 0.4, 1.0))

            return {
                "center": center,
                "radius": max(1, int(major / 2)),
                "axes": (axes[0] / 2.0, axes[1] / 2.0),
                "angle": float(angle),
                "confidence": confidence,
                "method": "contour_ellipse",
                "detected": True,
            }
        except Exception as exc:
            logger.debug("Contour detection failed: %s", exc)
            return None

    def _detect_via_hough(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            min_dim = min(h, w)
            blurred = cv2.medianBlur(gray, 11)

            min_r = max(5, int(min_dim * 0.10))
            max_r = max(min_r + 1, int(min_dim * 0.45))

            for param2 in [50, 40, 30, 20]:
                circles = cv2.HoughCircles(
                    blurred,
                    cv2.HOUGH_GRADIENT,
                    dp=1.2,
                    minDist=max(10, min_dim // 2),
                    param1=100,
                    param2=param2,
                    minRadius=min_r,
                    maxRadius=max_r,
                )
                if circles is not None:
                    rounded = np.round(circles[0, :]).astype("int")
                    x, y, r = max(rounded, key=lambda c: int(c[2]))
                    if not (r < x < w - r and r < y < h - r):
                        continue

                    confidence = self._calculate_circle_confidence(
                        gray, int(x), int(y), int(r), param2
                    )
                    return {
                        "center": (int(x), int(y)),
                        "radius": max(1, int(r)),
                        "axes": None,
                        "angle": 0.0,
                        "confidence": confidence,
                        "method": "hough_circle",
                        "detected": True,
                    }
            return None
        except Exception as exc:
            logger.debug("Hough detection failed: %s", exc)
            return None

    def _calculate_circle_confidence(
        self, gray: np.ndarray, x: int, y: int, r: int, param2: int
    ) -> float:
        angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        edge_strengths = []

        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobelx**2 + sobely**2)
        max_grad = float(gradient_mag.max()) if gradient_mag.size else 0.0
        if max_grad <= 0.0:
            return 0.3

        grad_u8 = (gradient_mag / max_grad * 255.0).astype(np.uint8)
        h, w = gray.shape
        for angle in angles:
            px = int(x + r * np.cos(angle))
            py = int(y + r * np.sin(angle))
            if 0 <= px < w and 0 <= py < h:
                edge_strengths.append(float(grad_u8[py, px]))

        if not edge_strengths:
            return 0.5

        avg_edge = float(np.mean(edge_strengths)) / 255.0
        param2_bonus = (param2 - 20) / 40.0
        confidence = avg_edge * 0.7 + param2_bonus * 0.3
        return float(min(max(confidence + 0.3, 0.0), 1.0))

    def _detect_via_color(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        try:
            h, w = image.shape[:2]
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            blurred = cv2.GaussianBlur(lab[:, :, 0], (15, 15), 0)
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            for mask in [binary, cv2.bitwise_not(binary)]:
                cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
                contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue

                largest = max(contours, key=cv2.contourArea)
                contour_area = cv2.contourArea(largest)
                if contour_area < h * w * 0.05 or len(largest) < 5:
                    continue

                ellipse = cv2.fitEllipse(largest)
                center_f, axes, angle = ellipse
                center = (int(center_f[0]), int(center_f[1]))
                major, minor = max(axes), min(axes)
                circularity = minor / major if major > 0 else 0.0

                if circularity > 0.65:
                    ellipse_area = np.pi * (axes[0] / 2.0) * (axes[1] / 2.0)
                    fill_ratio = contour_area / ellipse_area if ellipse_area > 0 else 0.0
                    confidence = float(min(fill_ratio * circularity * 0.7, 0.85))
                    return {
                        "center": center,
                        "radius": max(1, int(major / 2)),
                        "axes": (axes[0] / 2.0, axes[1] / 2.0),
                        "angle": float(angle),
                        "confidence": confidence,
                        "method": "color_segmentation",
                        "detected": True,
                    }
            return None
        except Exception as exc:
            logger.debug("Color detection failed: %s", exc)
            return None

    def _finalize_result(self, result: Dict[str, Any], image: np.ndarray) -> Dict[str, Any]:
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        center = result["center"]

        if result.get("axes"):
            axes = result["axes"]
            padded_axes = (
                max(1, int(axes[0] * (1.0 + self.padding_ratio))),
                max(1, int(axes[1] * (1.0 + self.padding_ratio))),
            )
            cv2.ellipse(mask, center, padded_axes, float(result["angle"]), 0, 360, 255, -1)
        else:
            radius = int(result["radius"])
            padded_radius = max(1, int(radius * (1.0 + self.padding_ratio)))
            cv2.circle(mask, center, padded_radius, 255, -1)

        result["mask"] = mask
        return result

    def draw_dish_outline(
        self,
        image: np.ndarray,
        detection_result: Dict[str, Any],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        """Draw the detected dish boundary on the image."""
        if not detection_result.get("detected", False):
            return image

        center = detection_result["center"]
        if detection_result.get("axes"):
            axes = (
                max(1, int(detection_result["axes"][0])),
                max(1, int(detection_result["axes"][1])),
            )
            angle = float(detection_result.get("angle", 0.0))
            cv2.ellipse(image, center, axes, angle, 0, 360, color, thickness)
        else:
            radius = max(1, int(detection_result["radius"]))
            cv2.circle(image, center, radius, color, thickness)
        return image

    def is_inside_dish(self, bbox: List[float], detection_result: Dict[str, Any]) -> bool:
        """Check if a bounding box center is inside the detected dish."""
        if not detection_result.get("detected", False):
            return True

        cx = int((bbox[0] + bbox[2]) / 2.0)
        cy = int((bbox[1] + bbox[3]) / 2.0)
        mask = detection_result.get("mask")
        if mask is not None:
            h, w = mask.shape[:2]
            if 0 <= cy < h and 0 <= cx < w:
                return bool(mask[cy, cx] > 0)
            return False
        return True
