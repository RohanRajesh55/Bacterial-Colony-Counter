"""Offline FastAPI integration tests covering prediction, history, PDF reports, admin, and feedback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from tests.conftest import (
    WEB_BACKEND_DIR,
    encode_image_bytes,
    load_backend_context,
    make_synthetic_plate,
)


class _FakeYOLO:
    def predict(self, image, draw_boxes: bool = True, conf_threshold: float = 0.4):
        annotated = image.copy() if draw_boxes else None
        out = {
            "total_count": 2,
            "class_counts": {
                "B.subtilis": {"count": 0, "avg_confidence": 0.0},
                "C.albicans": {"count": 0, "avg_confidence": 0.0},
                "Contamination": {"count": 0, "avg_confidence": 0.0},
                "Defect": {"count": 0, "avg_confidence": 0.0},
                "E.coli": {"count": 2, "avg_confidence": 0.85},
                "P.aeruginosa": {"count": 0, "avg_confidence": 0.0},
                "S.aureus": {"count": 0, "avg_confidence": 0.0},
            },
            "detections": [
                {"bbox": [100.0, 120.0, 160.0, 180.0], "confidence": 0.9, "class_name": "E.coli"},
                {"bbox": [200.0, 220.0, 260.0, 280.0], "confidence": 0.8, "class_name": "E.coli"},
            ],
        }
        if draw_boxes:
            out["annotated_image"] = annotated
        return out


class _FakeCNN:
    def predict(self, _image):
        return {
            "total_count": 11,
            "predicted_class": "S.aureus",
            "class_probabilities": {"S.aureus": 0.91},
            "class_counts": {"S.aureus": 11},
        }


def test_health_and_root(web_backend_ctx: dict[str, Any]):
    with TestClient(web_backend_ctx["app"]) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert root.json()["message"] == "Bacterial Colony Counter API"

        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "healthy"
        assert body["models"]["classic"] == "loaded"
        assert body["models"]["cnn"] == "not found"
        assert body["models"]["yolo"] == "not found"


def test_predict_classic_history_and_pdf_sanitization(web_backend_ctx: dict[str, Any]):
    plate_bytes = encode_image_bytes(make_synthetic_plate(colonies=6, seed=31), ".png")

    with TestClient(web_backend_ctx["app"]) as client:
        res = client.post(
            "/api/predict",
            files={"image": ('../../weird"plate.png', plate_bytes, "image/png")},
            data={"model_type": "classic", "show_boxes": "true"},
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["success"] is True
        assert payload["model_used"] == "classic"
        assert payload["total_count"] == 6
        assert payload["analysis_id"] is not None
        assert len(payload["detections"]) == 6
        # Normalized bbox coords must be preserved (previously stripped by Detection schema)
        first = payload["detections"][0]
        assert 0.0 <= first["xn"] <= 1.0
        assert 0.0 < first["wn"] <= 1.0

        # History reflects persisted prediction
        hist = client.get("/api/history/")
        assert hist.status_code == 200
        items = hist.json()
        assert len(items) == 1
        assert items[0]["totalCount"] == 6

        # PDF download escapes unsafe characters in Content-Disposition
        pdf_res = client.get(
            f"/api/reports/{payload['analysis_id']}/pdf",
            params={"lab_name": "Lab A", "researcher_name": "Dr. Test"},
        )
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"] == "application/pdf"
        assert pdf_res.content.startswith(b"%PDF")
        disp = pdf_res.headers["content-disposition"]
        assert ".." not in disp and "\n" not in disp

        # Delete record
        del_res = client.delete(f"/api/history/{payload['analysis_id']}")
        assert del_res.status_code == 200
        assert client.get("/api/history/").json() == []


def test_predict_mocked_yolo_and_cnn_and_missing_models(web_backend_ctx: dict[str, Any]):
    plate_bytes = encode_image_bytes(make_synthetic_plate(colonies=2), ".jpg")
    predict_router = web_backend_ctx["predict_router"]

    with TestClient(web_backend_ctx["app"]) as client:
        # Unloaded YOLO & CNN return 503 cleanly
        assert (
            client.post(
                "/api/predict",
                files={"image": ("dish.jpg", plate_bytes, "image/jpeg")},
                data={"model_type": "yolo"},
            ).status_code
            == 503
        )
        assert (
            client.post(
                "/api/predict",
                files={"image": ("dish.jpg", plate_bytes, "image/jpeg")},
                data={"model_type": "cnn"},
            ).status_code
            == 503
        )

        # Register mock models
        predict_router.set_models(_FakeCNN(), _FakeYOLO())

        yolo_res = client.post(
            "/api/predict",
            files={"image": ("dish.jpg", plate_bytes, "image/jpeg")},
            data={"model_type": "yolo", "show_boxes": "true", "confidence_threshold": "0.5"},
        )
        assert yolo_res.status_code == 200
        yolo_body = yolo_res.json()
        assert yolo_body["total_count"] == 2
        assert yolo_body["class_counts"][0]["confidence"] == 0.85
        assert yolo_body["detections"][0]["xn"] is not None
        assert yolo_body["heatmap_image"] is not None

        cnn_res = client.post(
            "/api/predict",
            files={"image": ("dish.jpg", plate_bytes, "image/jpeg")},
            data={"model_type": "cnn"},
        )
        assert cnn_res.status_code == 200
        assert cnn_res.json()["total_count"] == 11
        assert cnn_res.json()["class_counts"][0]["name"] == "S.aureus"


def test_predict_validation_and_rate_limiting(web_backend_ctx: dict[str, Any]):
    with TestClient(web_backend_ctx["app"]) as client:
        # Invalid MIME type
        bad_mime = client.post(
            "/api/predict",
            files={"image": ("notes.txt", b"hello", "text/plain")},
            data={"model_type": "classic"},
        )
        assert bad_mime.status_code == 400

        # Corrupt image payload
        corrupt = client.post(
            "/api/predict",
            files={"image": ("bad.png", b"not-a-png", "image/png")},
            data={"model_type": "classic"},
        )
        assert corrupt.status_code == 400

        # Image below 100x100 min dimension
        tiny_bytes = encode_image_bytes(make_synthetic_plate(size=(60, 60), colonies=0), ".png")
        tiny = client.post(
            "/api/predict",
            files={"image": ("tiny.png", tiny_bytes, "image/png")},
            data={"model_type": "classic"},
        )
        assert tiny.status_code == 400

        # NaN confidence rejected
        valid_bytes = encode_image_bytes(make_synthetic_plate(colonies=1), ".png")
        nan_res = client.post(
            "/api/predict",
            files={"image": ("ok.png", valid_bytes, "image/png")},
            data={"model_type": "classic", "confidence_threshold": "nan"},
        )
        assert nan_res.status_code == 400

        # Rate limiting check
        settings = web_backend_ctx["config"].get_settings()
        settings.rate_limit_rpm = 2
        web_backend_ctx["rate_limit"].reset_rate_limiter()

        assert (
            client.post(
                "/api/predict",
                files={"image": ("1.png", valid_bytes, "image/png")},
                data={"model_type": "classic"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/predict",
                files={"image": ("2.png", valid_bytes, "image/png")},
                data={"model_type": "classic"},
            ).status_code
            == 200
        )
        limited = client.post(
            "/api/predict",
            files={"image": ("3.png", valid_bytes, "image/png")},
            data={"model_type": "classic"},
        )
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers


def test_admin_auth_security_and_feedback_workflow(tmp_path: Path):
    # 1. Verify admin login returns 503 when ADMIN_PASSWORD is unset
    unconfigured_ctx = load_backend_context(WEB_BACKEND_DIR, tmp_path / "no_admin", admin_password=None)
    with TestClient(unconfigured_ctx["app"]) as client:
        res = client.post("/api/admin/login", json={"password": "anything"})
        assert res.status_code == 503
    unconfigured_ctx["database"].engine.dispose()

    # 2. Full authenticated admin + feedback workflow
    ctx = load_backend_context(WEB_BACKEND_DIR, tmp_path / "with_admin", admin_password="StrongPassword!1")
    plate_bytes = encode_image_bytes(make_synthetic_plate(colonies=4), ".png")

    with TestClient(ctx["app"]) as client:
        # Wrong password -> 401
        assert client.post("/api/admin/login", json={"password": "wrong"}).status_code == 401

        # Protected route without token -> 401
        assert client.get("/api/admin/stats").status_code == 401

        # Valid login
        login = client.post("/api/admin/login", json={"password": "StrongPassword!1"})
        assert login.status_code == 200
        token = login.json()["token"]
        headers = {"X-Admin-Token": token}

        # Submit feedback with PNG image
        fb = client.post(
            "/api/feedback",
            files={"image": ("dish.png", plate_bytes, "image/png")},
            data={
                "feedback_type": "count",
                "original_count": "3",
                "original_model": "classic",
                "correct_count": "4",
                "notes": "Missed one faint colony",
            },
        )
        assert fb.status_code == 200
        feedback_id = fb.json()["feedback_id"]

        # Image response preserves image/png MIME type
        img_res = client.get(f"/api/feedback/image/{feedback_id}")
        assert img_res.status_code == 200
        assert img_res.headers["content-type"] == "image/png"

        # Path traversal attempts blocked
        assert client.get("/api/feedback/image/..%2F..%2Fetc").status_code in (400, 404)
        assert client.delete("/api/feedback/bad..id", headers=headers).status_code == 400

        # Stats show 1 pending feedback
        stats = client.get("/api/admin/stats", headers=headers)
        assert stats.status_code == 200
        assert stats.json()["pending_feedback"] == 1

        # Save draft annotation & reject invalid class_id
        bad_ann = client.post(
            f"/api/feedback/{feedback_id}/annotate",
            headers=headers,
            json={"labels": [{"class_id": 99, "x_center": 0.5, "y_center": 0.5, "width": 0.1, "height": 0.1}]},
        )
        assert bad_ann.status_code == 422

        good_ann = client.post(
            f"/api/feedback/{feedback_id}/annotate",
            headers=headers,
            json={"labels": [{"class_id": 4, "x_center": 0.5, "y_center": 0.5, "width": 0.1, "height": 0.1}]},
        )
        assert good_ann.status_code == 200

        # Approve exports YOLO .txt + metadata .json + image
        approve = client.post(f"/api/feedback/{feedback_id}/approve", headers=headers)
        assert approve.status_code == 200
        retraining_dir = Path(ctx["config"].get_settings().retraining_dir)
        assert (retraining_dir / "labels" / f"{feedback_id}.txt").is_file()
        assert (retraining_dir / "labels" / f"{feedback_id}.json").is_file()
        assert (retraining_dir / "images" / f"{feedback_id}.png").is_file()

        # Logout revokes token
        assert client.post("/api/admin/logout", headers=headers).status_code == 200
        assert client.get("/api/admin/stats", headers=headers).status_code == 401

    ctx["database"].engine.dispose()


def test_cors_origins_parses_comma_separated_and_json(monkeypatch):
    """Settings.cors_origins must accept JSON arrays, comma-separated lists, and single URLs."""
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("web_cfg_cors", WEB_BACKEND_DIR / "config.py")
    cfg_mod = module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(cfg_mod)

    monkeypatch.setenv("CORS_ORIGINS", "https://app.workers.dev")
    assert cfg_mod.Settings().cors_origins == ["https://app.workers.dev"]

    monkeypatch.setenv("CORS_ORIGINS", "https://app.workers.dev, http://localhost:3000")
    assert cfg_mod.Settings().cors_origins == ["https://app.workers.dev", "http://localhost:3000"]

    monkeypatch.setenv("CORS_ORIGINS", '["https://one.example", "https://two.example"]')
    assert cfg_mod.Settings().cors_origins == ["https://one.example", "https://two.example"]
