"""Deterministic synthetic golden test cases for offline regression evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class GoldenCase:
    """Single golden benchmark scenario with known ground-truth metadata."""

    case_id: str
    category: str
    image: np.ndarray
    expected_dish_detected: bool
    expected_center: Tuple[int, int] | None
    expected_count: int
    description: str


def _make_base_plate(
    rng: np.random.Generator,
    size: Tuple[int, int] = (800, 800),
    center: Tuple[int, int] | None = None,
    axes: Tuple[int, int] | None = None,
    angle: float = 0.0,
    bg_color: Tuple[int, int, int] = (25, 25, 28),
    agar_color: Tuple[int, int, int] = (45, 50, 58),
    noise_std: float = 2.0,
    rim_glare: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int], Tuple[int, int]]:
    h, w = size
    cx, cy = center or (w // 2, h // 2)
    ax, ay = axes or (min(h, w) // 3, min(h, w) // 3)

    img = np.full((h, w, 3), bg_color, dtype=np.float32)
    dish_mask = np.zeros((h, w), dtype=np.uint8)

    cv2.ellipse(img, (cx, cy), (ax, ay), angle, 0, 360, agar_color, -1)
    cv2.ellipse(img, (cx, cy), (ax, ay), angle, 0, 360, (185, 190, 195), 3)
    if rim_glare:
        cv2.ellipse(img, (cx, cy), (ax - 5, ay - 5), angle, 0, 360, (240, 240, 245), 4)

    cv2.ellipse(dish_mask, (cx, cy), (ax, ay), angle, 0, 360, 255, -1)

    if noise_std > 0:
        img += rng.normal(0.0, noise_std, size=(h, w, 3)).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8), dish_mask, (cx, cy), (ax, ay)


def _sample_colony_points(
    rng: np.random.Generator,
    dish_mask: np.ndarray,
    count: int,
    min_dist: int = 24,
    edge_margin: int = 28,
) -> list[Tuple[int, int]]:
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (edge_margin * 2 + 1, edge_margin * 2 + 1)
    )
    safe_mask = cv2.erode(dish_mask, kernel)
    ys, xs = np.where(safe_mask > 0)
    if len(xs) == 0:
        return []

    points: list[Tuple[int, int]] = []
    attempts = 0
    while len(points) < count and attempts < count * 80:
        attempts += 1
        idx = int(rng.integers(0, len(xs)))
        px, py = int(xs[idx]), int(ys[idx])
        if all((px - qx) ** 2 + (py - qy) ** 2 >= min_dist**2 for qx, qy in points):
            points.append((px, py))
    return points


def _draw_colony(
    img: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    color: Tuple[int, int, int],
) -> None:
    cv2.circle(img, center, radius, color, -1)
    cv2.GaussianBlur(img, (3, 3), 0, dst=img)


def build_golden_cases() -> list[GoldenCase]:
    """Generate the deterministic 10-case benchmark suite."""
    cases: list[GoldenCase] = []

    # 1. Centered sparse bright colonies on dark agar
    rng = np.random.default_rng(101)
    img, mask, center, _ = _make_base_plate(rng)
    pts = _sample_colony_points(rng, mask, count=12, min_dist=40, edge_margin=36)
    for pt in pts:
        cv2.circle(img, pt, 8, (225, 230, 235), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cases.append(
        GoldenCase(
            case_id="centered_sparse_bright",
            category="standard",
            image=img,
            expected_dish_detected=True,
            expected_center=center,
            expected_count=len(pts),
            description="12 bright well-separated colonies on centered dark agar",
        )
    )

    # 2. Dense plate with 40 smaller colonies
    rng = np.random.default_rng(102)
    img, mask, center, _ = _make_base_plate(rng)
    pts = _sample_colony_points(rng, mask, count=40, min_dist=26, edge_margin=34)
    for pt in pts:
        cv2.circle(img, pt, 6, (210, 220, 230), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cases.append(
        GoldenCase(
            case_id="dense_bright_plate",
            category="density",
            image=img,
            expected_dish_detected=True,
            expected_center=center,
            expected_count=len(pts),
            description="40 small bright colonies packed on dark agar",
        )
    )

    # 3. Light agar with dark colonies (polarity inversion)
    rng = np.random.default_rng(103)
    img, mask, center, _ = _make_base_plate(
        rng, bg_color=(28, 30, 32), agar_color=(215, 205, 185)
    )
    pts = _sample_colony_points(rng, mask, count=15, min_dist=36, edge_margin=36)
    for pt in pts:
        cv2.circle(img, pt, 8, (65, 55, 50), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cases.append(
        GoldenCase(
            case_id="light_agar_dark_colonies",
            category="polarity",
            image=img,
            expected_dish_detected=True,
            expected_center=center,
            expected_count=len(pts),
            description="15 dark colonies on light cream agar",
        )
    )

    # 4. Off-center elliptical dish (perspective tilt)
    rng = np.random.default_rng(104)
    img, mask, center, _ = _make_base_plate(
        rng, size=(700, 900), center=(560, 320), axes=(240, 190), angle=20.0
    )
    pts = _sample_colony_points(rng, mask, count=10, min_dist=38, edge_margin=38)
    for pt in pts:
        cv2.circle(img, pt, 8, (230, 235, 240), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cases.append(
        GoldenCase(
            case_id="off_center_tilted_dish",
            category="geometry",
            image=img,
            expected_dish_detected=True,
            expected_center=center,
            expected_count=len(pts),
            description="Off-center tilted elliptical plate with 10 colonies",
        )
    )

    # 5. Touching colony pairs (watershed peak separation)
    rng = np.random.default_rng(105)
    img, mask, center, _ = _make_base_plate(rng)
    pair_centers = _sample_colony_points(rng, mask, count=6, min_dist=70, edge_margin=45)
    for px, py in pair_centers:
        cv2.circle(img, (px - 7, py), 8, (230, 230, 235), -1)
        cv2.circle(img, (px + 7, py), 8, (230, 230, 235), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cases.append(
        GoldenCase(
            case_id="touching_colony_pairs",
            category="segmentation",
            image=img,
            expected_dish_detected=True,
            expected_center=center,
            expected_count=len(pair_centers) * 2,
            description="6 pairs of touching colonies (12 total CFUs) requiring peak splitting",
        )
    )

    # 6. Uneven illumination gradient
    rng = np.random.default_rng(106)
    img, mask, center, _ = _make_base_plate(rng, agar_color=(70, 75, 80))
    yy, xx = np.mgrid[0:800, 0:800]
    grad = ((xx + yy) / 1600.0 * 65.0).astype(np.float32)
    img_f = img.astype(np.float32)
    for c in range(3):
        img_f[:, :, c] = np.where(mask > 0, img_f[:, :, c] + grad, img_f[:, :, c])
    img = np.clip(img_f, 0, 255).astype(np.uint8)
    pts = _sample_colony_points(rng, mask, count=14, min_dist=36, edge_margin=36)
    for pt in pts:
        cv2.circle(img, pt, 7, (240, 242, 245), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cases.append(
        GoldenCase(
            case_id="uneven_illumination_gradient",
            category="lighting",
            image=img,
            expected_dish_detected=True,
            expected_center=center,
            expected_count=len(pts),
            description="14 colonies across strong diagonal illumination gradient",
        )
    )

    # 7. Rim glare artifact exclusion
    rng = np.random.default_rng(107)
    img, mask, center, _ = _make_base_plate(rng, rim_glare=True)
    pts = _sample_colony_points(rng, mask, count=8, min_dist=42, edge_margin=42)
    for pt in pts:
        cv2.circle(img, pt, 8, (225, 230, 235), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cases.append(
        GoldenCase(
            case_id="rim_glare_artifact",
            category="artifact",
            image=img,
            expected_dish_detected=True,
            expected_center=center,
            expected_count=len(pts),
            description="8 interior colonies with bright plastic rim reflection ring",
        )
    )

    # 8. Sterile empty plate (0 colonies)
    rng = np.random.default_rng(108)
    img, _, center, _ = _make_base_plate(rng, noise_std=2.5)
    cases.append(
        GoldenCase(
            case_id="sterile_empty_plate",
            category="negative",
            image=img,
            expected_dish_detected=True,
            expected_center=center,
            expected_count=0,
            description="Sterile control plate with zero colonies",
        )
    )

    # 9. Low contrast subtle colonies
    rng = np.random.default_rng(109)
    img, mask, center, _ = _make_base_plate(rng, agar_color=(90, 95, 100), noise_std=1.5)
    pts = _sample_colony_points(rng, mask, count=10, min_dist=40, edge_margin=38)
    for pt in pts:
        cv2.circle(img, pt, 7, (145, 150, 155), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cases.append(
        GoldenCase(
            case_id="low_contrast_subtle",
            category="lighting",
            image=img,
            expected_dish_detected=True,
            expected_center=center,
            expected_count=len(pts),
            description="10 low-contrast colonies (+55 intensity delta)",
        )
    )

    # 10. Non-dish random background (negative dish detection test)
    rng = np.random.default_rng(110)
    noise_img = rng.integers(0, 256, size=(800, 800, 3), dtype=np.uint8)
    cases.append(
        GoldenCase(
            case_id="non_dish_noise_negative",
            category="negative",
            image=noise_img,
            expected_dish_detected=False,
            expected_center=None,
            expected_count=0,
            description="Non-petri random textured frame to test false-positive resilience",
        )
    )

    return cases
