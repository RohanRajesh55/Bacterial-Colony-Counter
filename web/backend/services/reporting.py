"""PDF report generation service using fpdf2."""

import base64
from datetime import datetime, timezone
import io
from typing import Optional

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from PIL import Image

import db_models as models


def _safe_text(value: Optional[str], fallback: str = "N/A") -> str:
    """Sanitize text for FPDF core Latin-1 Helvetica fonts."""
    text = (value or fallback).strip() or fallback
    return text.encode("latin-1", errors="replace").decode("latin-1")


class PDFReport(FPDF):
    lab_name: Optional[str] = None
    researcher_name: Optional[str] = None

    def header(self):
        self.set_font("helvetica", "B", 16)
        self.cell(0, 10, "Bacterial Colony Analysis Report", align="C")
        self.ln(8)

        if self.lab_name:
            self.set_font("helvetica", "I", 10)
            self.cell(0, 6, _safe_text(self.lab_name), align="C")
            self.ln(6)

        self.ln(4)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")
        if self.researcher_name:
            self.set_x(10)
            self.cell(0, 10, f"Researcher: {_safe_text(self.researcher_name)}", align="L")


def generate_pdf_report(
    analysis: models.Analysis,
    lab_name: Optional[str] = None,
    researcher_name: Optional[str] = None,
) -> bytes:
    """Generate a compact PDF report for an analysis record."""
    pdf = PDFReport()
    pdf.lab_name = lab_name
    pdf.researcher_name = researcher_name

    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    timestamp = analysis.timestamp or datetime.now(timezone.utc)
    filename_display = _safe_text(analysis.filename, "unknown")
    if len(filename_display) > 36:
        filename_display = filename_display[:33] + "..."

    pdf.set_font("helvetica", "B", 10)
    pdf.cell(25, 6, "File Name:", align="L")
    pdf.set_font("helvetica", "", 10)
    pdf.cell(80, 6, filename_display, align="L")

    pdf.set_font("helvetica", "B", 10)
    pdf.cell(25, 6, "Date:", align="L")
    pdf.set_font("helvetica", "", 10)
    pdf.cell(0, 6, timestamp.strftime("%Y-%m-%d %H:%M:%S"), align="L")
    pdf.ln(6)

    pdf.set_font("helvetica", "B", 10)
    pdf.cell(25, 6, "Model:", align="L")
    pdf.set_font("helvetica", "", 10)
    pdf.cell(80, 6, _safe_text((analysis.model_used or "unknown").upper()), align="L")

    pdf.set_font("helvetica", "B", 10)
    pdf.cell(25, 6, "Total Count:", align="L")
    pdf.set_font("helvetica", "", 10)
    pdf.cell(0, 6, str(analysis.total_count if analysis.total_count is not None else 0), align="L")
    pdf.ln(10)

    def decode_img(b64_str: Optional[str]) -> Optional[io.BytesIO]:
        if not b64_str:
            return None
        payload = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
        try:
            return io.BytesIO(base64.b64decode(payload))
        except Exception:
            return None

    y_start = pdf.get_y()

    pdf.set_font("helvetica", "B", 11)
    pdf.cell(0, 8, "Classification Breakdown")
    pdf.ln(8)

    pdf.set_font("helvetica", "B", 9)
    pdf.set_fill_color(240, 240, 240)
    pdf.cell(50, 7, "Class Name", border=1, fill=True)
    pdf.cell(20, 7, "Count", border=1, fill=True)
    pdf.cell(20, 7, "Conf", border=1, fill=True)
    pdf.ln()

    pdf.set_font("helvetica", "", 9)
    row_height = 6
    for detail in analysis.details or []:
        pdf.cell(50, row_height, _safe_text(detail.class_name), border=1)
        pdf.cell(20, row_height, str(detail.count), border=1)
        conf = f"{detail.confidence:.2f}" if detail.confidence is not None else "-"
        pdf.cell(20, row_height, conf, border=1)
        pdf.ln()

    table_bottom_y = pdf.get_y()

    original_img = decode_img(analysis.thumbnail_base64)
    img_height_mm = 0.0
    if original_img:
        pdf.set_xy(110, y_start)
        pdf.set_font("helvetica", "B", 11)
        pdf.cell(0, 8, "Original Preview")
        try:
            with Image.open(original_img) as pil_img:
                w_px, h_px = pil_img.size
                aspect = h_px / max(w_px, 1)

            target_w = 80.0
            target_h = target_w * aspect
            if target_h > 80.0:
                target_h = 80.0
                target_w = target_h / max(aspect, 1e-6)

            img_height_mm = target_h
            original_img.seek(0)
            pdf.image(original_img, x=110, y=y_start + 10, w=target_w, h=target_h)
        except Exception:
            pdf.set_xy(110, y_start + 10)
            pdf.cell(80, 10, "[Image Error]", border=1, align="C")
            img_height_mm = 10.0

    current_y = max(table_bottom_y, y_start + 10 + img_height_mm)
    pdf.set_y(current_y + 10)

    if pdf.get_y() > 220:
        pdf.add_page()

    pdf.set_font("helvetica", "B", 12)
    pdf.cell(0, 10, "Analysis Visualization", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    img_width = 90.0
    spacing = 10.0
    x_left = 10.0
    x_right = 10.0 + img_width + spacing
    y_imgs = pdf.get_y()

    annotated_stream = decode_img(analysis.annotated_base64)
    heatmap_stream = decode_img(analysis.heatmap_base64)

    h_ann = 0.0
    h_heat = 0.0
    if annotated_stream:
        try:
            with Image.open(annotated_stream) as pil_img:
                h_ann = img_width * (pil_img.size[1] / max(pil_img.size[0], 1))
            annotated_stream.seek(0)
        except Exception:
            pass

    if heatmap_stream:
        try:
            with Image.open(heatmap_stream) as pil_img:
                h_heat = img_width * (pil_img.size[1] / max(pil_img.size[0], 1))
            heatmap_stream.seek(0)
        except Exception:
            pass

    max_img_h = max(h_ann, h_heat)
    if pdf.get_y() + max_img_h + 20 > 280:
        pdf.add_page()
        y_imgs = pdf.get_y()

    if annotated_stream:
        pdf.set_xy(x_left, y_imgs)
        pdf.set_font("helvetica", "B", 10)
        pdf.cell(img_width, 6, "Detected Colonies", align="C")
        try:
            pdf.image(annotated_stream, x=x_left, y=y_imgs + 7, w=img_width)
        except Exception:
            pass

    if heatmap_stream:
        pdf.set_xy(x_right, y_imgs)
        pdf.set_font("helvetica", "B", 10)
        pdf.cell(img_width, 6, "Density Heatmap", align="C")
        try:
            pdf.image(heatmap_stream, x=x_right, y=y_imgs + 7, w=img_width)
        except Exception:
            pass

    return bytes(pdf.output())
