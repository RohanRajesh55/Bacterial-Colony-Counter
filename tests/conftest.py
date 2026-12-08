"""Shared offline fixtures and helpers for Bacterial Colony Counter tests."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from typing import Any, Generator, Tuple

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_BACKEND_DIR = REPO_ROOT / "web" / "backend"
HF_BACKEND_DIR = REPO_ROOT / "cfu-counter-backend"


def make_synthetic_plate(
    size: Tuple[int, int] = (600, 600),
    colonies: int = 8,
    seed: int = 42,
    light_agar: bool = False,
    center: Tuple[int, int] | None = None,
    axes: Tuple[int, int] | None = None,
    angle: float = 0.0,
) -> np.ndarray:
    """Create a deterministic synthetic petri dish BGR image."""
    rng = np.random.default_rng(seed)
    h, w = size
    cx, cy = center or (w // 2, h // 2)
    ax, ay = axes or (min(h, w) // 3, min(h, w) // 3)

    bg = (28, 28, 30)
    agar = (210, 200, 180) if light_agar else (45, 50, 56)
    colony_color = (60, 50, 48) if light_agar else (230, 235, 240)

    img = np.full((h, w, 3), bg, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(img, (cx, cy), (ax, ay), angle, 0, 360, agar, -1)
    cv2.ellipse(img, (cx, cy), (ax, ay), angle, 0, 360, (180, 185, 190), 2)
    cv2.ellipse(mask, (cx, cy), (ax, ay), angle, 0, 360, 255, -1)

    if colonies > 0:
        eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55)))
        ys, xs = np.where(eroded > 0)
        pts: list[Tuple[int, int]] = []
        attempts = 0
        while len(pts) < colonies and attempts < colonies * 100:
            attempts += 1
            idx = int(rng.integers(0, len(xs)))
            px, py = int(xs[idx]), int(ys[idx])
            if all((px - qx) ** 2 + (py - qy) ** 2 >= 36**2 for qx, qy in pts):
                pts.append((px, py))
        for pt in pts:
            cv2.circle(img, pt, 7, colony_color, -1)
        img = cv2.GaussianBlur(img, (3, 3), 0)

    return img


def encode_image_bytes(img: np.ndarray, ext: str = ".png") -> bytes:
    """Encode BGR numpy image to PNG or JPEG bytes."""
    ok, buf = cv2.imencode(ext, img)
    assert ok, f"Failed to encode image as {ext}"
    return buf.tobytes()


def load_backend_context(
    backend_dir: Path, tmp_path: Path, admin_password: str | None = "TestSecret!99"
) -> dict[str, Any]:
    """
    Import a backend app cleanly in isolation with an ephemeral SQLite DB and storage dirs.
    Clears colliding module names ('config', 'database', 'db_models', 'main', 'routers', 'schemas', 'services', 'models')
    before loading so web/backend and cfu-counter-backend can both be tested in one process.
    """
    isolated_modules = (
        "config",
        "database",
        "db_models",
        "main",
        "models",
        "routers",
        "schemas",
        "services",
    )
    for mod_name in list(sys.modules):
        if mod_name == "__main__":
            continue
        if mod_name in isolated_modules or any(
            mod_name.startswith(f"{prefix}.") for prefix in isolated_modules
        ):
            del sys.modules[mod_name]

    for dir_str in (str(WEB_BACKEND_DIR), str(HF_BACKEND_DIR)):
        while dir_str in sys.path:
            sys.path.remove(dir_str)
    sys.path.insert(0, str(backend_dir))

    tmp_path.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "test_app.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_file}"
    os.environ["FEEDBACK_DIR"] = str(tmp_path / "feedback_data")
    os.environ["RETRAINING_DIR"] = str(tmp_path / "retraining")
    os.environ["CNN_MODEL_PATH"] = str(tmp_path / "missing_cnn.pth")
    os.environ["YOLO_MODEL_PATH"] = str(tmp_path / "missing_yolo.pt")
    os.environ["RATE_LIMIT_RPM"] = "60"
    os.environ["ADMIN_LOGIN_RATE_LIMIT_RPM"] = "10"
    if admin_password is not None:
        os.environ["ADMIN_PASSWORD"] = admin_password
    else:
        os.environ.pop("ADMIN_PASSWORD", None)

    config_mod = importlib.import_module("config")
    config_mod.get_settings.cache_clear()

    database_mod = importlib.import_module("database")
    database_mod.init_db()

    main_mod = importlib.import_module("main")
    predict_router_mod = importlib.import_module("routers.predict")
    admin_router_mod = importlib.import_module("routers.admin")
    rate_limit_mod = importlib.import_module("services.rate_limit")
    admin_router_mod.reset_admin_state()
    rate_limit_mod.reset_rate_limiter()

    return {
        "app": main_mod.app,
        "config": config_mod,
        "database": database_mod,
        "predict_router": predict_router_mod,
        "admin_router": admin_router_mod,
        "rate_limit": rate_limit_mod,
    }


@pytest.fixture()
def web_backend_ctx(tmp_path: Path) -> Generator[dict[str, Any], None, None]:
    ctx = load_backend_context(WEB_BACKEND_DIR, tmp_path)
    yield ctx
    ctx["database"].engine.dispose()
