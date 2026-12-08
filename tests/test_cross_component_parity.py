"""Cross-component parity tests across Core library, CLI, Web Backend, HF Backend, and Frontend schemas."""

from __future__ import annotations

import json
from pathlib import Path
import re

import cv2
from fastapi.testclient import TestClient
import yaml

from core.cli import main as cli_main
from core.counter import ClassicalColonyCounter, DEFAULT_CLASSES
from core.detector import PetriDishDetector as CoreDetector
from tests.conftest import (
    HF_BACKEND_DIR,
    REPO_ROOT,
    WEB_BACKEND_DIR,
    encode_image_bytes,
    load_backend_context,
    make_synthetic_plate,
)


def test_core_cli_and_api_counting_parity(tmp_path: Path, capsys):
    """Core library, CLI, and FastAPI classic endpoint must produce identical counts and boxes."""
    plate = make_synthetic_plate(colonies=7, seed=77)
    img_path = tmp_path / "parity.png"
    cv2.imwrite(str(img_path), plate)

    # 1. Direct Python core call
    core_res = ClassicalColonyCounter().count(plate, draw_boxes=False)

    # 2. CLI call
    assert cli_main(["count", str(img_path), "--include-boxes"]) == 0
    cli_res = json.loads(capsys.readouterr().out)

    # 3. Web backend FastAPI call
    ctx = load_backend_context(WEB_BACKEND_DIR, tmp_path / "web")
    with TestClient(ctx["app"]) as client:
        api_res = client.post(
            "/api/predict",
            files={"image": ("parity.png", encode_image_bytes(plate, ".png"), "image/png")},
            data={"model_type": "classic", "show_boxes": "true"},
        ).json()
    ctx["database"].engine.dispose()

    assert core_res["total_count"] == cli_res["total_count"] == api_res["total_count"] == 7

    core_boxes = [(d["x"], d["y"], d["w"], d["h"]) for d in core_res["detections"]]
    cli_boxes = [(d["x"], d["y"], d["w"], d["h"]) for d in cli_res["detections"]]
    api_boxes = [(d["x"], d["y"], d["w"], d["h"]) for d in api_res["detections"]]
    assert core_boxes == cli_boxes == api_boxes


def test_petri_dish_detector_parity_across_core_and_backends():
    """Core detector and both backend PetriDishDetector modules must match identically."""
    import importlib.util

    def load_detector_cls(file_path: Path, mod_name: str):
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        return mod.PetriDishDetector

    web_cls = load_detector_cls(
        WEB_BACKEND_DIR / "models" / "petri_dish_detector.py", "web_dish_det"
    )
    hf_cls = load_detector_cls(
        HF_BACKEND_DIR / "models" / "petri_dish_detector.py", "hf_dish_det"
    )

    core_det = CoreDetector()
    web_det = web_cls()
    hf_det = hf_cls()

    for img in (
        make_synthetic_plate(colonies=5, seed=1),
        make_synthetic_plate(size=(650, 820), center=(510, 290), axes=(210, 155), angle=18.0, seed=2),
    ):
        r_core = core_det.detect(img)
        r_web = web_det.detect(img)
        r_hf = hf_det.detect(img)

        assert r_core["detected"] == r_web["detected"] == r_hf["detected"] is True
        assert r_core["method"] == r_web["method"] == r_hf["method"]
        assert r_core["center"] == r_web["center"] == r_hf["center"]
        assert r_core["radius"] == r_web["radius"] == r_hf["radius"]
        assert abs(r_core["confidence"] - r_web["confidence"]) < 1e-6
        assert abs(r_core["confidence"] - r_hf["confidence"]) < 1e-6


def test_web_and_hf_backend_api_parity(tmp_path: Path):
    """web/backend and cfu-counter-backend must share identical routes and prediction responses."""
    plate_bytes = encode_image_bytes(make_synthetic_plate(colonies=5, seed=55), ".png")

    web_ctx = load_backend_context(WEB_BACKEND_DIR, tmp_path / "web_api")
    with TestClient(web_ctx["app"]) as web_client:
        web_routes = {
            (r.path, tuple(sorted(r.methods or [])))
            for r in web_ctx["app"].routes
            if hasattr(r, "methods")
        }
        web_pred = web_client.post(
            "/api/predict",
            files={"image": ("dish.png", plate_bytes, "image/png")},
            data={"model_type": "classic"},
        ).json()
    web_ctx["database"].engine.dispose()

    hf_ctx = load_backend_context(HF_BACKEND_DIR, tmp_path / "hf_api")
    with TestClient(hf_ctx["app"]) as hf_client:
        hf_routes = {
            (r.path, tuple(sorted(r.methods or [])))
            for r in hf_ctx["app"].routes
            if hasattr(r, "methods")
        }
        hf_pred = hf_client.post(
            "/api/predict",
            files={"image": ("dish.png", plate_bytes, "image/png")},
            data={"model_type": "classic"},
        ).json()
    hf_ctx["database"].engine.dispose()

    assert web_routes == hf_routes
    assert web_pred["total_count"] == hf_pred["total_count"] == 5
    assert web_pred["detections"] == hf_pred["detections"]


def test_class_schema_parity_across_python_yaml_and_frontend():
    """All 7 bacterial classes must match identically across core, backend, YOLO YAML, and React UI."""
    expected = list(DEFAULT_CLASSES)

    # 1. YOLO data.yaml (training and backend)
    yolo_yaml = yaml.safe_load((REPO_ROOT / "yolo" / "data.yaml").read_text(encoding="utf-8"))
    backend_yaml = yaml.safe_load(
        (WEB_BACKEND_DIR / "models" / "yolo" / "data.yaml").read_text(encoding="utf-8")
    )
    assert yolo_yaml["names"] == expected
    assert backend_yaml["names"] == expected

    # 2. Backend Settings
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("web_cfg_parity", WEB_BACKEND_DIR / "config.py")
    cfg_mod = module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(cfg_mod)
    assert cfg_mod.Settings().class_names == expected

    # 3. Frontend AnnotationEditor & ResultsDisplay & FeedbackButton
    ann_src = (
        REPO_ROOT / "web" / "frontend" / "src" / "components" / "AnnotationEditor.jsx"
    ).read_text(encoding="utf-8")
    results_src = (
        REPO_ROOT / "web" / "frontend" / "src" / "components" / "ResultsDisplay.jsx"
    ).read_text(encoding="utf-8")
    for cls_name in expected:
        assert re.search(rf"['\"]{re.escape(cls_name)}['\"]", ann_src), f"Missing {cls_name} in AnnotationEditor"
        assert re.search(rf"['\"]{re.escape(cls_name)}['\"]", results_src), f"Missing {cls_name} in ResultsDisplay"
