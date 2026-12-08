"""
Feedback API router.
Handles user feedback for incorrect predictions to enable model retraining.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import shutil
from typing import List, Literal, Optional
import uuid

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from config import get_settings
from routers.admin import get_current_admin
from services.preprocessing import detect_image_format, preprocess_image

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Feedback"])

FEEDBACK_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ALLOWED_FEEDBACK_TYPES = {"count", "classification", "both", "other"}
ALLOWED_MODELS = {"cnn", "yolo", "classic"}
MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def _get_feedback_dir() -> Path:
    path = Path(get_settings().feedback_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _get_retraining_dir() -> Path:
    path = Path(get_settings().retraining_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resolve_feedback_path(feedback_id: str) -> Path:
    if not FEEDBACK_ID_PATTERN.match(feedback_id):
        raise HTTPException(status_code=400, detail="Invalid feedback ID format")

    base_dir = _get_feedback_dir().resolve()
    target = (base_dir / feedback_id).resolve()
    if not target.is_relative_to(base_dir) or target == base_dir:
        raise HTTPException(status_code=400, detail="Invalid feedback path")
    return target


@router.post("/feedback")
async def submit_feedback(
    image: UploadFile = File(..., description="Original image that was analyzed"),
    feedback_type: Literal["count", "classification", "both", "other"] = Form(
        ..., description="Type: count, classification, both, other"
    ),
    original_count: int = Form(..., ge=0, description="Model's predicted count"),
    original_model: Literal["cnn", "yolo", "classic"] = Form(
        ..., description="Model used: cnn, yolo, or classic"
    ),
    original_classes: str = Form("", description="JSON string of original class predictions"),
    correct_count: Optional[int] = Form(None, ge=0, description="User-provided correct count"),
    correct_class: Optional[str] = Form(None, description="User-provided correct class"),
    notes: Optional[str] = Form("", description="Additional user notes"),
):
    """Store user feedback and validated image in a structured directory."""
    settings = get_settings()
    content = await image.read()
    if len(content) > settings.max_image_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size is {settings.max_image_size_mb}MB.",
        )

    decoded, decode_err = preprocess_image(content)
    if decode_err or decoded is None:
        raise HTTPException(status_code=400, detail=decode_err or "Invalid image file.")

    detected_fmt = detect_image_format(content)
    suffix = Path(image.filename or "").suffix.lower()
    if suffix not in MEDIA_TYPES:
        suffix = f".{detected_fmt}" if detected_fmt in {"png", "webp"} else ".jpg"

    feedback_dir = _get_feedback_dir()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    feedback_id = f"{timestamp}_{uuid.uuid4().hex[:8]}"
    feedback_folder = feedback_dir / feedback_id
    feedback_folder.mkdir(parents=True, exist_ok=True)

    try:
        image_path = feedback_folder / f"image{suffix}"
        image_path.write_bytes(content)

        try:
            original_class_data = json.loads(original_classes) if original_classes else []
        except json.JSONDecodeError:
            original_class_data = []

        original_predictions = {
            "model_used": original_model,
            "predicted_count": original_count,
            "class_predictions": original_class_data,
        }
        (feedback_folder / "original_predictions.json").write_text(
            json.dumps(original_predictions, indent=2), encoding="utf-8"
        )

        feedback_data = {
            "feedback_id": feedback_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "feedback_type": feedback_type,
            "original_count": original_count,
            "predicted_count": original_count,
            "corrections": {
                "correct_count": correct_count,
                "correct_class": correct_class,
            },
            "notes": (notes or "")[:2000],
            "image_filename": f"image{suffix}",
            "status": "pending",
        }
        (feedback_folder / "feedback.json").write_text(
            json.dumps(feedback_data, indent=2), encoding="utf-8"
        )

        master_log = feedback_dir / "feedback_log.jsonl"
        log_entry = {
            "feedback_id": feedback_id,
            "timestamp": feedback_data["timestamp"],
            "feedback_type": feedback_type,
            "original_count": original_count,
            "correct_count": correct_count,
            "correct_class": correct_class,
            "model_used": original_model,
        }
        with open(master_log, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(log_entry) + "\n")

        logger.info("Feedback saved: %s", feedback_id)
        return JSONResponse(
            {
                "success": True,
                "feedback_id": feedback_id,
                "message": "Feedback saved successfully. Thank you for helping improve the model!",
            }
        )
    except HTTPException:
        raise
    except Exception as exc:
        shutil.rmtree(feedback_folder, ignore_errors=True)
        logger.error("Error saving feedback: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to save feedback")


@router.get("/feedback/stats")
async def get_feedback_stats():
    """Get statistics about collected feedback."""
    feedback_dir = _get_feedback_dir()
    master_log = feedback_dir / "feedback_log.jsonl"
    if not master_log.exists():
        return {"total_feedback": 0, "by_type": {}, "by_model": {}}

    try:
        by_type: dict[str, int] = {}
        by_model: dict[str, int] = {}
        count = 0
        for line in master_log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            count += 1
            ft = entry.get("feedback_type", "unknown")
            by_type[ft] = by_type.get(ft, 0) + 1
            model = entry.get("model_used", "unknown")
            by_model[model] = by_model.get(model, 0) + 1
        return {"total_feedback": count, "by_type": by_type, "by_model": by_model}
    except Exception as exc:
        logger.error("Error reading feedback stats: %s", exc)
        return {"total_feedback": 0, "by_type": {}, "by_model": {}}


@router.get("/feedback/list", dependencies=[Depends(get_current_admin)])
async def list_feedback(status: str = "pending"):
    """List feedback entries filtered by status."""
    feedback_dir = _get_feedback_dir()
    entries = []
    for feedback_path in feedback_dir.iterdir():
        if not feedback_path.is_dir():
            continue
        json_path = feedback_path / "feedback.json"
        if not json_path.exists():
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            if data.get("status") != status:
                continue
            data["id"] = feedback_path.name
            if "original_count" not in data and "predicted_count" not in data:
                orig_pred_path = feedback_path / "original_predictions.json"
                if orig_pred_path.exists():
                    op_data = json.loads(orig_pred_path.read_text(encoding="utf-8"))
                    data["original_count"] = op_data.get("predicted_count")
                    data["predicted_count"] = op_data.get("predicted_count")
            entries.append(data)
        except Exception as exc:
            logger.warning("Failed to read feedback JSON in %s: %s", feedback_path, exc)

    entries.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
    return entries


@router.get("/feedback/image/{feedback_id}")
async def get_feedback_image(feedback_id: str):
    """Serve the image associated with a feedback entry."""
    feedback_path = _resolve_feedback_path(feedback_id)
    if not feedback_path.is_dir():
        raise HTTPException(status_code=404, detail="Feedback not found")

    for file in feedback_path.iterdir():
        suffix = file.suffix.lower()
        if suffix in MEDIA_TYPES:
            return Response(content=file.read_bytes(), media_type=MEDIA_TYPES[suffix])

    raise HTTPException(status_code=404, detail="Image not found")


@router.delete("/feedback/{feedback_id}", dependencies=[Depends(get_current_admin)])
async def delete_feedback(feedback_id: str):
    """Delete (reject) a feedback entry."""
    feedback_path = _resolve_feedback_path(feedback_id)
    if not feedback_path.is_dir():
        raise HTTPException(status_code=404, detail="Feedback not found")

    try:
        shutil.rmtree(feedback_path)
        return {"success": True, "message": "Feedback deleted"}
    except Exception as exc:
        logger.error("Error deleting feedback %s: %s", feedback_id, exc)
        raise HTTPException(status_code=500, detail="Failed to delete feedback")


class LabelItem(BaseModel):
    class_id: int = Field(..., ge=0)
    x_center: float = Field(..., ge=0.0, le=1.0)
    y_center: float = Field(..., ge=0.0, le=1.0)
    width: float = Field(..., gt=0.0, le=1.0)
    height: float = Field(..., gt=0.0, le=1.0)


class ApproveRequest(BaseModel):
    labels: Optional[List[LabelItem]] = None


def _validate_label_classes(labels: List[LabelItem]) -> None:
    num_classes = len(get_settings().class_names)
    for lbl in labels:
        if lbl.class_id >= num_classes:
            raise HTTPException(
                status_code=422,
                detail=f"class_id {lbl.class_id} exceeds configured classes ({num_classes})",
            )


@router.post("/feedback/{feedback_id}/approve", dependencies=[Depends(get_current_admin)])
async def approve_feedback(feedback_id: str, request: Optional[ApproveRequest] = Body(None)):
    """Approve feedback for retraining and export YOLO annotations."""
    feedback_path = _resolve_feedback_path(feedback_id)
    if not feedback_path.is_dir():
        raise HTTPException(status_code=404, detail="Feedback not found")

    if request and request.labels:
        _validate_label_classes(request.labels)

    try:
        json_path = feedback_path / "feedback.json"
        data = json.loads(json_path.read_text(encoding="utf-8"))
        data["status"] = "approved"
        json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        retraining_dir = _get_retraining_dir()
        (retraining_dir / "images").mkdir(parents=True, exist_ok=True)
        (retraining_dir / "labels").mkdir(parents=True, exist_ok=True)

        image_file = next(
            (f for f in feedback_path.iterdir() if f.suffix.lower() in MEDIA_TYPES),
            None,
        )
        if image_file is not None:
            dest_img_path = retraining_dir / "images" / f"{feedback_id}{image_file.suffix}"
            shutil.copy2(image_file, dest_img_path)

            label_path = retraining_dir / "labels" / f"{feedback_id}.txt"
            json_meta_path = retraining_dir / "labels" / f"{feedback_id}.json"

            meta_data = {
                "original_feedback_id": feedback_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "notes": data.get("notes", ""),
                "corrections": data.get("corrections", ""),
            }

            if request and request.labels:
                lines = [
                    f"{lbl.class_id} {lbl.x_center} {lbl.y_center} {lbl.width} {lbl.height}"
                    for lbl in request.labels
                ]
                label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                meta_data["labels"] = [lbl.model_dump() for lbl in request.labels]
            else:
                draft_path = feedback_path / "labels.json"
                if draft_path.exists():
                    draft_labels = json.loads(draft_path.read_text(encoding="utf-8"))
                    lines = [
                        f"{lbl['class_id']} {lbl['x_center']} {lbl['y_center']} {lbl['width']} {lbl['height']}"
                        for lbl in draft_labels
                    ]
                    label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    meta_data["labels"] = draft_labels

            json_meta_path.write_text(json.dumps(meta_data, indent=2), encoding="utf-8")

        return {"success": True, "message": "Feedback approved for retraining"}
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error approving feedback %s: %s", feedback_id, exc)
        raise HTTPException(status_code=500, detail="Failed to approve feedback")


@router.post("/feedback/{feedback_id}/annotate", dependencies=[Depends(get_current_admin)])
async def save_annotation_draft(feedback_id: str, request: ApproveRequest):
    """Save annotation draft without approving (stays in feedback queue)."""
    feedback_path = _resolve_feedback_path(feedback_id)
    if not feedback_path.is_dir():
        raise HTTPException(status_code=404, detail="Feedback not found")

    if request.labels:
        _validate_label_classes(request.labels)

    try:
        draft_path = feedback_path / "labels.json"
        labels_data = [lbl.model_dump() for lbl in (request.labels or [])]
        draft_path.write_text(json.dumps(labels_data, indent=2), encoding="utf-8")
        return {"success": True, "message": "Draft saved"}
    except Exception as exc:
        logger.error("Error saving draft %s: %s", feedback_id, exc)
        raise HTTPException(status_code=500, detail="Failed to save draft")
