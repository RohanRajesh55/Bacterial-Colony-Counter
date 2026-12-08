"""PDF reports API router."""

from pathlib import Path
import re
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session

from database import get_db
import db_models as models
from services.reporting import generate_pdf_report

router = APIRouter(prefix="/api/reports", tags=["Reports"])


def _safe_download_filename(raw_name: Optional[str], analysis_id: int) -> str:
    base = Path(raw_name or "analysis").name
    sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._") or "analysis"
    return f"report_{sanitized}_{analysis_id}.pdf"


@router.get("/{id}/pdf")
def get_report_pdf(
    id: int,
    lab_name: Optional[str] = None,
    researcher_name: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Generate and download a PDF report for an analysis."""
    analysis = db.query(models.Analysis).filter(models.Analysis.id == id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")

    pdf_bytes = generate_pdf_report(analysis, lab_name, researcher_name)
    filename = _safe_download_filename(analysis.filename, id)

    return Response(
        content=bytes(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
