"""Colony spatial density heatmap generation service."""

from typing import Optional

import cv2
import numpy as np


def generate_heatmap(image: Optional[np.ndarray], detections: list) -> Optional[np.ndarray]:
    """
    Generate a Gaussian density heatmap overlay from YOLO/classical detections.

    Args:
        image: Original BGR image.
        detections: List of detection dicts containing ``bbox`` [x1, y1, x2, y2].

    Returns:
        Heatmap overlay image (BGR), or None if input image is None.
    """
    if image is None:
        return None

    height, width = image.shape[:2]
    if not detections:
        return image

    density_map = np.zeros((height, width), dtype=np.float32)
    sigma = max(width, height) / 40.0

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cx = min(max(int((x1 + x2) / 2), 0), width - 1)
        cy = min(max(int((y1 + y2) / 2), 0), height - 1)
        density_map[cy, cx] += 1.0

    density_map = cv2.GaussianBlur(density_map, (0, 0), sigmaX=sigma, sigmaY=sigma)
    norm_map = cv2.normalize(density_map, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    heatmap_color = cv2.applyColorMap(norm_map.astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.6, heatmap_color, 0.4, 0)
