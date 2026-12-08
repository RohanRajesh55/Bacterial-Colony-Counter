"""
Image preprocessing service.
Provides utilities for image decoding, validation, caching, and encoding.
Uses core.preprocessing when available.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import logging
import os
from pathlib import Path
import sys
import threading
from typing import Any, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Try importing installed core package first; fall back to repo root when running locally
PIPELINE_AVAILABLE = False
PreprocessingPipeline = None  # type: ignore[assignment]
try:
    from core.preprocessing import PreprocessingPipeline as _CorePipeline

    PreprocessingPipeline = _CorePipeline
    PIPELINE_AVAILABLE = True
except ImportError:
    repo_root = Path(__file__).resolve().parents[3] if len(Path(__file__).resolve().parents) > 3 else None
    if repo_root and (repo_root / "core" / "preprocessing.py").is_file():
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        try:
            from core.preprocessing import PreprocessingPipeline as _RepoPipeline

            PreprocessingPipeline = _RepoPipeline
            PIPELINE_AVAILABLE = True
        except ImportError as exc:
            logger.warning("Core preprocessing module not available: %s", exc)

PREPROCESSING_CONFIG = {
    "pipeline_version": os.getenv("PREPROCESSING_VERSION", "v1.0.0"),
    "max_dimension": int(os.getenv("PREPROCESSING_MAX_DIM", "2048")),
    "timeout_seconds": float(os.getenv("PREPROCESSING_TIMEOUT", "2.0")),
    "clahe_clip_limit": float(os.getenv("PREPROCESSING_CLAHE_CLIP", "2.0")),
    "rim_crop_ratio": float(os.getenv("PREPROCESSING_RIM_RATIO", "1.02")),
    "min_radius_ratio": float(os.getenv("PREPROCESSING_MIN_RADIUS", "0.15")),
    "max_radius_ratio": float(os.getenv("PREPROCESSING_MAX_RADIUS", "0.70")),
    "hough_param2": int(os.getenv("PREPROCESSING_HOUGH_PARAM2", "25")),
    "min_dist_ratio": float(os.getenv("PREPROCESSING_MIN_DIST", "0.3")),
    "use_sisr": False,
}

_pipeline: Optional[Any] = None
_pipeline_lock = threading.Lock()
_preprocess_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
_cache_lock = threading.Lock()
MAX_CACHE_SIZE = 20

ALLOWED_IMAGE_SIGNATURES = {
    "jpeg": lambda b: b.startswith(b"\xff\xd8\xff"),
    "png": lambda b: b.startswith(b"\x89PNG\r\n\x1a\n"),
    "webp": lambda b: len(b) >= 12 and b[:4] == b"RIFF" and b[8:12] == b"WEBP",
    "bmp": lambda b: b.startswith(b"BM"),
}


def detect_image_format(image_bytes: bytes) -> Optional[str]:
    """Identify image format from magic bytes."""
    for fmt, check in ALLOWED_IMAGE_SIGNATURES.items():
        if check(image_bytes):
            return fmt
    return None


def get_pipeline() -> Optional[Any]:
    """Get or create the lazy preprocessing pipeline instance."""
    global _pipeline
    if _pipeline is None and PIPELINE_AVAILABLE and PreprocessingPipeline is not None:
        with _pipeline_lock:
            if _pipeline is None:
                try:
                    _pipeline = PreprocessingPipeline(
                        output_dir="temp_preprocessing",
                        config=PREPROCESSING_CONFIG,
                    )
                    logger.info(
                        "Preprocessing pipeline initialized: %s",
                        PREPROCESSING_CONFIG["pipeline_version"],
                    )
                except Exception as exc:
                    logger.error("Failed to initialize preprocessing pipeline: %s", exc)
    return _pipeline


def compute_image_hash(image: np.ndarray) -> str:
    """Compute a deterministic hash of image contents and shape for caching."""
    hasher = hashlib.sha256()
    hasher.update(str(image.shape).encode("ascii"))
    hasher.update(image.tobytes())
    return hasher.hexdigest()


def enhance_image(image: np.ndarray, use_cache: bool = True) -> Tuple[np.ndarray, dict[str, Any]]:
    """Apply advanced preprocessing with bounded thread-safe LRU caching."""
    pipeline = get_pipeline()
    if pipeline is None:
        return image, {
            "status": "skipped",
            "error": "Pipeline not available",
            "processing_time_ms": 0,
        }

    img_hash = compute_image_hash(image) if use_cache else ""
    if use_cache:
        with _cache_lock:
            cached = _preprocess_cache.get(img_hash)
            if cached is not None:
                _preprocess_cache.move_to_end(img_hash)
                return cached["processed"].copy(), {**cached["metadata"], "cache_hit": True}

    try:
        result = pipeline.process_image(image)
        processed = result["processed"]
        metadata = result["metadata"]

        if use_cache and metadata.get("status") == "success" and processed is not None:
            with _cache_lock:
                if len(_preprocess_cache) >= MAX_CACHE_SIZE:
                    _preprocess_cache.popitem(last=False)
                _preprocess_cache[img_hash] = {
                    "processed": processed.copy(),
                    "metadata": dict(metadata),
                }

        return processed, {**metadata, "cache_hit": False}
    except Exception as exc:
        logger.error("Preprocessing failed: %s", exc)
        return image, {
            "status": "failed",
            "error": str(exc),
            "processing_time_ms": 0,
            "cache_hit": False,
        }


def isolate_petri_dish(image: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Isolate the petri dish from the background."""
    pipeline = get_pipeline()
    if pipeline is None:
        return image, None

    try:
        mask, center, _ = pipeline.isolate_petri_dish(image)
        if center is not None and mask is not None:
            masked = cv2.bitwise_and(image, image, mask=mask)
            return masked, mask
        return image, None
    except Exception as exc:
        logger.warning("Dish isolation failed: %s", exc)
        return image, None


def preprocess_image(image_bytes: bytes) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Decode and validate an uploaded image."""
    if not image_bytes:
        return None, "Uploaded file is empty."

    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            return None, "Failed to decode image. Please upload a valid JPEG or PNG image."

        h, w = image.shape[:2]
        if h < 100 or w < 100:
            return None, "Image too small. Minimum size is 100x100 pixels."

        if h > 8000 or w > 8000:
            return None, "Image too large. Maximum size is 8000x8000 pixels."

        logger.info("Image loaded: %dx%d", w, h)
        return image, None
    except Exception as exc:
        logger.error("Error decoding image: %s", exc)
        return None, f"Error processing image: {exc}"


def encode_image_to_base64(image: np.ndarray, format: str = "jpg", quality: int = 90) -> str:
    """Encode a numpy BGR image to a base64 data URI string."""
    if format.lower() == "png":
        success, buffer = cv2.imencode(".png", image)
        mime_type = "image/png"
    else:
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        success, buffer = cv2.imencode(".jpg", image, encode_params)
        mime_type = "image/jpeg"

    if not success:
        raise ValueError("Failed to encode image")

    b64_string = base64.b64encode(buffer).decode("utf-8")
    return f"data:{mime_type};base64,{b64_string}"


def resize_for_display(image: np.ndarray, max_size: int = 1024) -> np.ndarray:
    """Resize image for display while preserving aspect ratio."""
    h, w = image.shape[:2]
    if max(h, w) <= max_size:
        return image

    if w > h:
        new_w = max_size
        new_h = max(1, int(h * max_size / w))
    else:
        new_h = max_size
        new_w = max(1, int(w * max_size / h))

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
