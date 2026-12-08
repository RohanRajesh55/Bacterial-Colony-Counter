"""SQLAlchemy ORM models for stored colony analyses."""

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=_utc_now)
    filename = Column(String, index=True)
    model_used = Column(String)
    total_count = Column(Integer)
    confidence_threshold = Column(Float, nullable=True)

    thumbnail_base64 = Column(Text, nullable=True)
    annotated_base64 = Column(Text, nullable=True)
    heatmap_base64 = Column(Text, nullable=True)

    details = relationship(
        "AnalysisDetail", back_populates="analysis", cascade="all, delete-orphan"
    )


class AnalysisDetail(Base):
    __tablename__ = "analysis_details"

    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id"))
    class_name = Column(String)
    count = Column(Integer)
    confidence = Column(Float)

    analysis = relationship("Analysis", back_populates="details")
