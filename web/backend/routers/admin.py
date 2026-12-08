"""Admin authentication and management API router."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import secrets
import threading
import time
from typing import Dict

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from config import get_settings
from database import get_db
import db_models as models
from services.rate_limit import limit_admin_login_requests

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/admin", tags=["Admin"])

# In-memory token store: token -> expiration monotonic timestamp
_token_lock = threading.Lock()
VALID_TOKENS: Dict[str, float] = {}

API_KEY_HEADER = APIKeyHeader(name="X-Admin-Token", auto_error=False)


class LoginRequest(BaseModel):
    password: str


def _prune_expired_tokens(now: float) -> None:
    expired = [tok for tok, exp in VALID_TOKENS.items() if exp <= now]
    for tok in expired:
        del VALID_TOKENS[tok]


def reset_admin_state() -> None:
    """Clear active admin tokens (intended for tests)."""
    with _token_lock:
        VALID_TOKENS.clear()


@router.post("/login", dependencies=[Depends(limit_admin_login_requests)])
async def admin_login(login_data: LoginRequest):
    settings = get_settings()
    if not settings.admin_password:
        raise HTTPException(
            status_code=503,
            detail="Admin access is not configured. Set ADMIN_PASSWORD in environment.",
        )

    password_ok = secrets.compare_digest(
        login_data.password.encode("utf-8"),
        settings.admin_password.encode("utf-8"),
    )
    if not password_ok:
        raise HTTPException(status_code=401, detail="Invalid password")

    now = time.monotonic()
    token = secrets.token_urlsafe(32)
    ttl = max(60, int(settings.admin_token_ttl_seconds))
    with _token_lock:
        _prune_expired_tokens(now)
        VALID_TOKENS[token] = now + ttl
    return {"success": True, "token": token, "expires_in": ttl}


@router.post("/logout")
async def admin_logout(token: str = Depends(API_KEY_HEADER)):
    if token:
        with _token_lock:
            VALID_TOKENS.pop(token, None)
    return {"success": True}


async def get_current_admin(token: str = Depends(API_KEY_HEADER)):
    """Dependency to protect admin routes."""
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")

    now = time.monotonic()
    with _token_lock:
        _prune_expired_tokens(now)
        exp = VALID_TOKENS.get(token)
        if exp is None or exp <= now:
            VALID_TOKENS.pop(token, None)
            raise HTTPException(status_code=401, detail="Not authenticated")
    return token


@router.get("/stats", dependencies=[Depends(get_current_admin)])
async def get_system_stats(db: Session = Depends(get_db)):
    """Get aggregated system statistics for dashboard."""
    settings = get_settings()
    total_analyses = db.query(models.Analysis).count()
    total_colonies = db.query(func.sum(models.Analysis.total_count)).scalar() or 0

    class_dist_query = (
        db.query(
            models.AnalysisDetail.class_name,
            func.sum(models.AnalysisDetail.count),
        )
        .group_by(models.AnalysisDetail.class_name)
        .all()
    )
    class_distribution = {name: int(count or 0) for name, count in class_dist_query}

    pending_count = 0
    feedback_dir = Path(settings.feedback_dir)
    if feedback_dir.exists():
        for feedback_path in feedback_dir.iterdir():
            if feedback_path.is_dir():
                json_path = feedback_path / "feedback.json"
                if json_path.exists():
                    try:
                        data = json.loads(json_path.read_text(encoding="utf-8"))
                        if data.get("status") == "pending":
                            pending_count += 1
                    except Exception:
                        pass

    return {
        "total_analyses": total_analyses,
        "total_colonies": int(total_colonies),
        "class_distribution": class_distribution,
        "pending_feedback": pending_count,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/history", dependencies=[Depends(get_current_admin)])
async def get_admin_history(db: Session = Depends(get_db)):
    """Get full history for database management."""
    analyses = (
        db.query(models.Analysis).order_by(models.Analysis.timestamp.desc()).all()
    )
    return [
        {
            "id": a.id,
            "timestamp": a.timestamp,
            "filename": a.filename,
            "model_used": a.model_used,
            "total_count": a.total_count,
        }
        for a in analyses
    ]


@router.delete("/history/{id}", dependencies=[Depends(get_current_admin)])
async def delete_admin_history_entry(id: int, db: Session = Depends(get_db)):
    """Delete a specific analysis record."""
    analysis = db.query(models.Analysis).filter(models.Analysis.id == id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")

    db.delete(analysis)
    db.commit()
    return {"success": True, "message": "Record deleted"}
