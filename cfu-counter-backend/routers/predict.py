"""
Prediction API router.
Handles image upload, validation, and model inference ('yolo', 'cnn', or 'classic').
"""

import logging
import math
from pathlib import Path
import sys
import time
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from config import get_settings
from database import get_db
import db_models as models
from schemas import ClassCount, PredictionResponse
from services import encode_image_to_base64, preprocess_image
from services.preprocessing import resize_for_display
from services.rate_limit import limit_predict_requests
from services.visualization import generate_heatmap

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Prediction"])

cnn_model: Any = None
yolo_model: Any = None

ALLOWED_UPLOAD_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "application/octet-stream",
}


def set_models(cnn: Any, yolo: Any) -> None:
    """Set model instances from main app."""
    global cnn_model, yolo_model
    cnn_model = cnn
    yolo_model = yolo


def get_loaded_models() -> tuple[Any, Any]:
    """Return currently registered model instances."""
    return cnn_model, yolo_model


def _run_classic_count(img_array) -> dict[str, Any]:
    """Run deterministic OpenCV colony counter baseline (zero external weights)."""
    try:
        from core.counter import ClassicalColonyCounter
    except ImportError:
        repo_root = Path(__file__).resolve().parents[3]
        if (repo_root / "core" / "counter.py").is_file() and str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from core.counter import ClassicalColonyCounter

    counter = ClassicalColonyCounter()
    res = counter.count(img_array, draw_boxes=True)
    detections = [
        {
            "bbox": [d["x"], d["y"], d["x"] + d["w"], d["y"] + d["h"]],
            "confidence": float(d["confidence"]),
            "class_name": d.get("label", "Colony"),
        }
        for d in res["detections"]
    ]
    avg_conf = (
        sum(d["confidence"] for d in detections) / len(detections)
        if detections
        else 0.0
    )
    return {
        "total_count": res["total_count"],
        "class_counts": {"Colony": {"count": res["total_count"], "avg_confidence": avg_conf}},
        "detections": detections,
        "annotated_image": res["annotated_image"],
    }


def save_analysis(
    db: Session,
    filename: str,
    model_type: str,
    total_count: int,
    class_counts: list[ClassCount],
    confidence: float,
    processed_b64: str,
    annotated_b64: Optional[str] = None,
    heatmap_b64: Optional[str] = None,
):
    """Persist analysis summary and class counts to SQLite."""
    try:
        db_analysis = models.Analysis(
            filename=filename,
            model_used=model_type,
            total_count=total_count,
            confidence_threshold=confidence,
            thumbnail_base64=processed_b64,
            annotated_base64=annotated_b64,
            heatmap_base64=heatmap_b64,
        )
        db.add(db_analysis)
        db.commit()
        db.refresh(db_analysis)

        for cc in class_counts:
            detail = models.AnalysisDetail(
                analysis_id=db_analysis.id,
                class_name=cc.name,
                count=cc.count,
                confidence=cc.confidence or 0.0,
            )
            db.add(detail)
        db.commit()
        return db_analysis
    except Exception as exc:
        logger.error("Failed to save to DB: %s", exc)
        return None


def _format_detection_entries(detections: list[dict[str, Any]], orig_w: int, orig_h: int) -> list[dict[str, Any]]:
    formatted = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        conf = float(det["confidence"])
        label = det["class_name"]
        bw = max(0.0, float(x2) - float(x1))
        bh = max(0.0, float(y2) - float(y1))
        formatted.append(
            {
                "x": int(x1),
                "y": int(y1),
                "w": int(bw),
                "h": int(bh),
                "xn": float(x1 / max(orig_w, 1)),
                "yn": float(y1 / max(orig_h, 1)),
                "wn": float(bw / max(orig_w, 1)),
                "hn": float(bh / max(orig_h, 1)),
                "label": label,
                "confidence": conf,
            }
        )
    return formatted


@router.post(
    "/predict",
    response_model=PredictionResponse,
    dependencies=[Depends(limit_predict_requests)],
)
async def predict(
    image: UploadFile = File(..., description="Petri dish image to analyze"),
    model_type: Literal["cnn", "yolo", "classic"] = Form(
        "yolo", description="Model to use for prediction ('yolo', 'cnn', or 'classic')"
    ),
    show_boxes: bool = Form(True, description="Draw bounding boxes (YOLO/Classic)"),
    confidence_threshold: float = Form(
        0.40, description="Confidence threshold for YOLO (0.05-0.99)"
    ),
    db: Session = Depends(get_db),
):
    """Analyze a petri dish image for bacterial colonies."""
    settings = get_settings()

    if not math.isfinite(confidence_threshold):
        raise HTTPException(status_code=400, detail="confidence_threshold must be finite.")

    if image.content_type and image.content_type.lower() not in ALLOWED_UPLOAD_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {image.content_type}. Please upload a JPEG or PNG image.",
        )

    contents = await image.read()
    filename = Path(image.filename or "upload.jpg").name
    if len(contents) > settings.max_image_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size is {settings.max_image_size_mb}MB.",
        )

    img_array, error = preprocess_image(contents)
    if error or img_array is None:
        raise HTTPException(status_code=400, detail=error or "Invalid image payload.")

    try:
        if model_type == "cnn":
            if cnn_model is None:
                raise HTTPException(status_code=503, detail="CNN model not loaded.")

            t0 = time.perf_counter()
            result = cnn_model.predict(img_array)
            logger.info("Inference Time (CNN): %.2fms", (time.perf_counter() - t0) * 1000.0)

            scale = float(settings.cnn_calibration_factor)
            class_counts = [
                ClassCount(
                    name=name,
                    count=int(result["class_counts"].get(name, 0) * scale),
                    confidence=result["class_probabilities"].get(name, 0.0),
                )
                for name in settings.class_names
                if result["class_counts"].get(name, 0) > 0 or name == result["predicted_class"]
            ]

            total_count = int(result["total_count"] * scale)
            display_img = resize_for_display(img_array, 800)
            processed_b64 = encode_image_to_base64(display_img)
            db_analysis = save_analysis(
                db, filename, "cnn", total_count, class_counts, 0.0, processed_b64
            )

            return PredictionResponse(
                success=True,
                analysis_id=db_analysis.id if db_analysis else None,
                model_used="cnn",
                total_count=total_count,
                class_counts=class_counts,
                processed_image=processed_b64,
                annotated_image=None,
            )

        if model_type == "classic":
            t0 = time.perf_counter()
            result = _run_classic_count(img_array)
            logger.info("Inference Time (Classic): %.2fms", (time.perf_counter() - t0) * 1000.0)

            class_counts = [
                ClassCount(
                    name="Colony",
                    count=result["total_count"],
                    confidence=result["class_counts"]["Colony"]["avg_confidence"],
                )
            ] if result["total_count"] > 0 else []

            display_img = resize_for_display(img_array, 800)
            processed_b64 = encode_image_to_base64(display_img)

            annotated_b64 = None
            if show_boxes and result.get("annotated_image") is not None:
                annotated_display = resize_for_display(result["annotated_image"], 800)
                annotated_b64 = encode_image_to_base64(annotated_display)

            heatmap_b64 = None
            if result.get("detections"):
                heatmap_img = generate_heatmap(img_array, result["detections"])
                heatmap_b64 = encode_image_to_base64(resize_for_display(heatmap_img, 800))

            orig_h, orig_w = img_array.shape[:2]
            detections = _format_detection_entries(result.get("detections", []), orig_w, orig_h)
            db_analysis = save_analysis(
                db,
                filename,
                "classic",
                result["total_count"],
                class_counts,
                0.0,
                processed_b64,
                annotated_b64,
                heatmap_b64,
            )

            return PredictionResponse(
                success=True,
                analysis_id=db_analysis.id if db_analysis else None,
                model_used="classic",
                total_count=result["total_count"],
                class_counts=class_counts,
                processed_image=processed_b64,
                annotated_image=annotated_b64,
                heatmap_image=heatmap_b64,
                detections=detections,
            )

        # YOLO
        if yolo_model is None:
            raise HTTPException(status_code=503, detail="YOLO model not loaded.")

        conf_thresh = max(0.05, min(0.99, float(confidence_threshold)))
        t0 = time.perf_counter()
        result = yolo_model.predict(
            img_array, draw_boxes=show_boxes, conf_threshold=conf_thresh
        )
        logger.info("Inference Time (YOLO): %.2fms", (time.perf_counter() - t0) * 1000.0)

        class_counts = [
            ClassCount(
                name=name,
                count=result["class_counts"][name]["count"],
                confidence=result["class_counts"][name]["avg_confidence"],
            )
            for name in settings.class_names
            if result["class_counts"].get(name, {}).get("count", 0) > 0
        ]

        display_img = resize_for_display(img_array, 800)
        processed_b64 = encode_image_to_base64(display_img)

        annotated_b64 = None
        if show_boxes and "annotated_image" in result:
            annotated_display = resize_for_display(result["annotated_image"], 800)
            annotated_b64 = encode_image_to_base64(annotated_display)

        heatmap_b64 = None
        if "detections" in result:
            heatmap_img = generate_heatmap(img_array, result["detections"])
            heatmap_b64 = encode_image_to_base64(resize_for_display(heatmap_img, 800))

        db_analysis = save_analysis(
            db,
            filename,
            "yolo",
            result["total_count"],
            class_counts,
            conf_thresh,
            processed_b64,
            annotated_b64,
            heatmap_b64,
        )

        orig_h, orig_w = img_array.shape[:2]
        detections = _format_detection_entries(result.get("detections", []), orig_w, orig_h)

        return PredictionResponse(
            success=True,
            analysis_id=db_analysis.id if db_analysis else None,
            model_used="yolo",
            total_count=result["total_count"],
            class_counts=class_counts,
            processed_image=processed_b64,
            annotated_image=annotated_b64,
            heatmap_image=heatmap_b64,
            detections=detections,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Inference error: %s", exc, exc_info=True)
        return PredictionResponse(
            success=False,
            model_used=model_type,
            total_count=0,
            class_counts=[],
            processed_image="",
            error=f"Inference failed: {exc}",
        )
