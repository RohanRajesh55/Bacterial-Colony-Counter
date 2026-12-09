"""
Advanced Bacterial Colony Image Preprocessing Pipeline.

Features:
- LAB Color Space (L-channel normalization)
- Bilateral edge-preserving denoising
- Dynamic rim cropping via Hough Circle + Otsu contour fallback
- Morphological closing & Top-Hat background correction
- Watershed marker generation for touching colonies
- Failure logging and optional multi-process directory batching
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
from pathlib import Path
import time
import traceback
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)

try:
    from sisr import SISRUpscaler
except ImportError:
    SISRUpscaler = None


def ensure_bgr_uint8(img: np.ndarray) -> np.ndarray:
    """Validate and normalize an image array to 3-channel uint8 BGR."""
    if img is None or not isinstance(img, np.ndarray):
        raise ValueError("Input image must be a non-empty numpy.ndarray.")
    if img.size == 0 or img.ndim < 2:
        raise ValueError("Input image must have at least 2 dimensions and non-zero size.")

    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating) and img.max() <= 1.0 and img.min() >= 0.0:
            arr = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(img, 0, 255).astype(np.uint8)
    else:
        arr = img

    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr

    raise ValueError(f"Unsupported image shape: {arr.shape}")


class PreprocessingPipeline:
    """Configurable preprocessing pipeline for bacterial colony images."""

    DEFAULT_CONFIG: dict[str, Any] = {
        "pipeline_version": "v1.0.0",
        "min_radius_ratio": 0.25,
        "max_radius_ratio": 0.55,
        "rim_crop_ratio": 0.98,
        "bilateral_d": 9,
        "bilateral_sigma_color": 75,
        "bilateral_sigma_space": 75,
        "clahe_clip_limit": 2.0,
        "clahe_grid_size": (8, 8),
        "tophat_kernel_size": (25, 25),
        "threshold_method": "adaptive",
        "adaptive_block_size": 31,
        "adaptive_c": 5,
        "morph_open_kernel": 3,
        "dist_transform_mask_size": 5,
        "local_max_min_dist": 10,
        "max_dimension": 2048,
        "timeout_seconds": 2.0,
        "save_intermediate": False,
        "output_format": "png",
        "use_sisr": False,
    }

    def __init__(self, output_dir: str | Path = "processed_output", config: dict[str, Any] | None = None):
        """Initialize the pipeline without mutating disk state until outputs are written."""
        self.output_dir = Path(output_dir)
        self.failure_log_path = self.output_dir / "failures.txt"

        self.config: dict[str, Any] = dict(self.DEFAULT_CONFIG)
        if config:
            self.config.update(config)

        self.use_sisr = bool(self.config.get("use_sisr", False))
        if self.use_sisr and SISRUpscaler is not None:
            try:
                self.sisr = SISRUpscaler()
            except Exception as exc:
                logger.warning("Failed to initialize SISR upscaler: %s", exc)
                self.sisr = None
        else:
            self.sisr = None

    def _prepare_output_dir(self, reset_failure_log: bool = False) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if reset_failure_log and self.failure_log_path.exists():
            self.failure_log_path.unlink()

    def process_image(self, img: np.ndarray) -> dict[str, Any]:
        """Process an in-memory BGR image with dish isolation and CLAHE lighting normalization."""
        start_time = time.perf_counter()

        try:
            validated = ensure_bgr_uint8(img)
        except ValueError as exc:
            return {
                "processed": None,
                "mask": None,
                "dish_detected": False,
                "metadata": {
                    "pipeline_version": self.config["pipeline_version"],
                    "original_shape": getattr(img, "shape", None),
                    "processing_time_ms": int((time.perf_counter() - start_time) * 1000),
                    "status": "failed",
                    "error": str(exc),
                },
            }

        result: dict[str, Any] = {
            "processed": None,
            "mask": None,
            "dish_detected": False,
            "metadata": {
                "pipeline_version": self.config["pipeline_version"],
                "original_shape": tuple(int(x) for x in validated.shape),
                "processing_time_ms": 0,
                "status": "pending",
                "error": None,
            },
        }

        work_img = validated
        try:
            h, w = work_img.shape[:2]
            max_dim = int(self.config["max_dimension"])
            if max_dim > 0 and max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                work_img = cv2.resize(
                    work_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
                result["metadata"]["resized"] = True
                result["metadata"]["scale"] = float(scale)

            if self.sisr is not None:
                try:
                    work_img = self.sisr.upscale(work_img)
                    result["metadata"]["sisr_applied"] = True
                    result["metadata"]["new_shape"] = tuple(int(x) for x in work_img.shape)
                except Exception as exc:
                    result["metadata"]["sisr_error"] = str(exc)

            mask, center, radius = self.isolate_petri_dish(work_img)
            result["dish_detected"] = center is not None
            result["metadata"]["dish_center"] = (
                (int(center[0]), int(center[1])) if center is not None else None
            )
            result["metadata"]["dish_radius"] = int(radius) if radius is not None else None

            lab = cv2.cvtColor(work_img, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)

            clahe = cv2.createCLAHE(
                clipLimit=float(self.config["clahe_clip_limit"]),
                tileGridSize=tuple(self.config["clahe_grid_size"]),
            )
            enhanced_l = clahe.apply(l_channel)

            merged_lab = cv2.merge([enhanced_l, a_channel, b_channel])
            final_color = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

            if mask is not None:
                final_color = cv2.bitwise_and(final_color, final_color, mask=mask)

            result["processed"] = final_color
            result["mask"] = mask
            result["metadata"]["status"] = "success"
        except Exception as exc:
            logger.exception("Image preprocessing failed")
            result["metadata"]["status"] = "failed"
            result["metadata"]["error"] = str(exc)
            result["processed"] = work_img

        result["metadata"]["processing_time_ms"] = int((time.perf_counter() - start_time) * 1000)
        return result

    def isolate_petri_dish(
        self, img: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, int] | None, int | None]:
        """Detect and isolate the circular petri dish using Hough circles or contour fallback."""
        bgr = ensure_bgr_uint8(img)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.medianBlur(gray, 11)

        min_dim = min(gray.shape[:2])
        min_r = max(5, int(min_dim * float(self.config["min_radius_ratio"])))
        max_r = max(min_r + 1, int(min_dim * float(self.config["max_radius_ratio"])))

        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(10, int(min_dim * float(self.config.get("min_dist_ratio", 0.4)))),
            param1=int(self.config.get("hough_param1", 100)),
            param2=int(self.config.get("hough_param2", 25)),
            minRadius=min_r,
            maxRadius=max_r,
        )

        mask = np.zeros_like(gray)
        if circles is not None:
            rounded = np.round(circles[0, :]).astype("int")
            x, y, r = max(rounded, key=lambda c: int(c[2]))
            r = max(1, int(r * float(self.config["rim_crop_ratio"])))
            center = (int(x), int(y))
            logger.debug("Hough success: center=%s radius=%d", center, r)
            cv2.circle(mask, center, r, 255, -1)
            return mask, center, r

        logger.debug("Hough circles failed; attempting contour fallback.")
        return self.find_dish_via_contours(bgr, gray)

    def find_dish_via_contours(
        self, img: np.ndarray, gray: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, int] | None, int | None]:
        """Fallback method to find the dish using Otsu thresholding and largest contour."""
        try:
            h, w = gray.shape[:2]
            blur = cv2.GaussianBlur(gray, (21, 21), 0)
            _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            corners = [
                int(thresh[0, 0]),
                int(thresh[0, w - 1]),
                int(thresh[h - 1, 0]),
                int(thresh[h - 1, w - 1]),
            ]
            avg_corner = sum(corners) / 4.0
            if avg_corner > 127:
                thresh = cv2.bitwise_not(thresh)

            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return np.ones_like(gray) * 255, None, None

            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            image_area = h * w
            if area < (image_area * 0.05):
                return np.ones_like(gray) * 255, None, None

            (x, y), radius = cv2.minEnclosingCircle(largest)
            r_final = max(1, int(radius * float(self.config["rim_crop_ratio"])))
            mask = np.zeros_like(gray)
            center = (int(x), int(y))
            cv2.circle(mask, center, r_final, 255, -1)
            return mask, center, r_final
        except Exception as exc:
            logger.debug("Contour fallback exception: %s", exc)
            return np.ones_like(gray) * 255, None, None

    def apply_bilateral_filter(self, img: np.ndarray) -> np.ndarray:
        """Apply edge-preserving bilateral smoothing."""
        return cv2.bilateralFilter(
            img,
            int(self.config["bilateral_d"]),
            float(self.config["bilateral_sigma_color"]),
            float(self.config["bilateral_sigma_space"]),
        )

    def generate_markers(self, binary_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Generate watershed markers using distance transform and local maxima."""
        if binary_img is None or binary_img.size == 0:
            raise ValueError("binary_img must be a non-empty array.")

        binary_u8 = binary_img
        if binary_u8.ndim == 3:
            binary_u8 = cv2.cvtColor(binary_u8, cv2.COLOR_BGR2GRAY)
        if binary_u8.dtype != np.uint8:
            binary_u8 = (binary_u8 > 0).astype(np.uint8) * 255

        kernel = np.ones((3, 3), np.uint8)
        sure_bg = cv2.dilate(binary_u8, kernel, iterations=3)

        mask_size = int(self.config.get("dist_transform_mask_size", 5))
        dist_transform = cv2.distanceTransform(binary_u8, cv2.DIST_L2, mask_size)
        dilated_dist = cv2.dilate(dist_transform, kernel)

        max_dist = float(np.max(dist_transform)) if dist_transform.size else 0.0
        if max_dist > 0.0:
            peaks = (dist_transform == dilated_dist) & (dist_transform > 0.05 * max_dist)
        else:
            peaks = np.zeros_like(dist_transform, dtype=bool)
        sure_fg = (peaks.astype(np.uint8) * 255).astype(np.uint8)

        unknown = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        return markers, dist_transform

    def apply_unsharp_mask(
        self,
        img: np.ndarray,
        kernel_size: tuple[int, int] = (5, 5),
        sigma: float = 1.0,
        amount: float = 1.5,
        threshold: int = 0,
    ) -> np.ndarray:
        """Return a sharpened version of the image using unsharp masking."""
        blurred = cv2.GaussianBlur(img, kernel_size, sigma)
        img_f = img.astype(np.float32)
        blurred_f = blurred.astype(np.float32)
        sharpened = (float(amount) + 1.0) * img_f - float(amount) * blurred_f
        if threshold > 0:
            low_contrast = np.abs(img_f - blurred_f) < threshold
            sharpened = np.where(low_contrast, img_f, sharpened)
        return np.clip(sharpened, 0, 255).round().astype(np.uint8)

    def process_single(self, image_path: str | Path, save: bool = True) -> dict[str, Any]:
        """Process a single image file through the full preprocessing pipeline."""
        path = Path(image_path)
        img = cv2.imread(str(path))
        if img is None:
            return {"error": f"Could not read image: {path}"}

        results: dict[str, Any] = {"filename": path.name, "original_shape": img.shape}

        try:
            mask, center, radius = self.isolate_petri_dish(img)
            results["dish_detected"] = center is not None
            results["dish_center"] = center
            results["dish_radius"] = radius

            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)

            denoised_l = self.apply_bilateral_filter(l_channel)
            clahe = cv2.createCLAHE(
                clipLimit=float(self.config["clahe_clip_limit"]),
                tileGridSize=tuple(self.config["clahe_grid_size"]),
            )
            enhanced_l = clahe.apply(denoised_l)

            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            clean_l = cv2.morphologyEx(enhanced_l, cv2.MORPH_CLOSE, kernel_close)

            kernel_tophat = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, tuple(self.config["tophat_kernel_size"])
            )
            tophat_img = cv2.morphologyEx(clean_l, cv2.MORPH_TOPHAT, kernel_tophat)
            tophat_norm = cv2.normalize(tophat_img, None, 0, 255, cv2.NORM_MINMAX)
            sharpened_l = self.apply_unsharp_mask(tophat_norm, amount=2.0)

            merged_lab = cv2.merge([sharpened_l, a_channel, b_channel])
            final_color = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)
            binary = self.get_binary(sharpened_l, mask)

            if mask is not None:
                final_color = cv2.bitwise_and(final_color, final_color, mask=mask)

            results["final_processed"] = final_color
            results["binary"] = binary
            results["l_channel"] = l_channel
            results["enhanced_l"] = enhanced_l
            results["tophat"] = tophat_norm

            if save:
                self._prepare_output_dir(reset_failure_log=False)
                ext = self.config["output_format"]
                stem = path.stem
                cv2.imwrite(str(self.output_dir / f"{stem}_processed.{ext}"), final_color)

                if self.config["save_intermediate"]:
                    cv2.imwrite(
                        str(self.output_dir / f"{stem}_binary.{ext}"),
                        self.get_binary(tophat_img, mask),
                    )
                    cv2.imwrite(str(self.output_dir / f"{stem}_tophat.{ext}"), tophat_img)
        except Exception as exc:
            return {"error": str(exc), "traceback": traceback.format_exc()}

        return results

    def get_binary(self, tophat_img: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        """Compute binary thresholded image, masked to the detected petri dish."""
        if self.config["threshold_method"] == "otsu":
            _, binary = cv2.threshold(tophat_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            block_size = int(self.config["adaptive_block_size"])
            if block_size % 2 == 0:
                block_size += 1
            block_size = max(3, block_size)
            binary = cv2.adaptiveThreshold(
                tophat_img,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block_size,
                int(self.config["adaptive_c"]),
            )
        if mask is not None:
            binary = cv2.bitwise_and(binary, binary, mask=mask)
        return binary

    def log_failure(self, filename: str, error_msg: str) -> None:
        """Append failure details to the failure log file."""
        self._prepare_output_dir(reset_failure_log=False)
        with open(self.failure_log_path, "a", encoding="utf-8") as handle:
            handle.write(f"{filename}: {error_msg}\n")

    def process_directory(
        self,
        input_dir: str | Path,
        num_workers: int = 4,
        extensions: tuple[str, ...] = ("jpg", "jpeg", "png"),
    ) -> list[dict[str, Any]]:
        """Process a directory of images with failure logging."""
        self._prepare_output_dir(reset_failure_log=True)

        in_dir = Path(input_dir)
        if not in_dir.is_dir():
            raise FileNotFoundError(f"Input directory not found: {in_dir}")

        seen: dict[Path, Path] = {}
        for ext in extensions:
            for pattern in (f"*.{ext}", f"*.{ext.upper()}"):
                for path in in_dir.glob(pattern):
                    seen.setdefault(path.resolve(), path)

        image_paths = sorted(seen.values(), key=lambda p: p.name)
        logger.info("Found %d images to process in %s.", len(image_paths), in_dir)

        results: list[dict[str, Any]] = []
        failed_count = 0

        if num_workers <= 1 or len(image_paths) <= 1:
            for path in tqdm(image_paths, desc="Processing", disable=len(image_paths) <= 1):
                try:
                    result = self.process_single(path, save=True)
                    if "error" in result:
                        failed_count += 1
                        self.log_failure(path.name, result["error"])
                    else:
                        results.append({"filename": result["filename"]})
                except Exception as exc:
                    failed_count += 1
                    self.log_failure(path.name, str(exc))
        else:
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = {executor.submit(self.process_single, p, True): p for p in image_paths}
                for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
                    path = futures[future]
                    try:
                        result = future.result()
                        if "error" in result:
                            failed_count += 1
                            self.log_failure(path.name, result["error"])
                        else:
                            results.append({"filename": result["filename"]})
                    except Exception as exc:
                        failed_count += 1
                        self.log_failure(path.name, str(exc))

        logger.info(
            "Processing complete: %d successful, %d failed.", len(results), failed_count
        )
        return results


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Advanced Bacterial Colony Image Preprocessor")
    parser.add_argument("input_dir", help="Input directory containing images")
    parser.add_argument("--output", "-o", default="processed_output", help="Output directory")
    parser.add_argument("--workers", "-w", type=int, default=4, help="Number of parallel workers")
    parser.add_argument("--debug", action="store_true", help="Save intermediate images")

    args = parser.parse_args()
    pipeline = PreprocessingPipeline(
        output_dir=args.output, config={"save_intermediate": args.debug}
    )
    pipeline.process_directory(args.input_dir, num_workers=args.workers)
