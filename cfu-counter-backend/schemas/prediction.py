"""Pydantic schemas for prediction API requests and responses."""

from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class ClassCount(BaseModel):
    """Count of colonies for a specific class."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "E.coli",
                "count": 25,
                "confidence": 0.89,
            }
        }
    )

    name: str = Field(..., description="Bacterial class name")
    count: int = Field(..., description="Number of colonies detected")
    confidence: Optional[float] = Field(None, description="Average confidence")


class Detection(BaseModel):
    """Single colony detection bounding box."""

    x: int
    y: int
    w: int
    h: int
    xn: Optional[float] = Field(None, description="Normalized x coordinate [0, 1]")
    yn: Optional[float] = Field(None, description="Normalized y coordinate [0, 1]")
    wn: Optional[float] = Field(None, description="Normalized width [0, 1]")
    hn: Optional[float] = Field(None, description="Normalized height [0, 1]")
    label: str
    confidence: float


class PredictionResponse(BaseModel):
    """Response schema for prediction endpoint."""

    success: bool = Field(..., description="Whether prediction succeeded")
    analysis_id: Optional[int] = Field(None, description="Database ID of the analysis")
    model_used: str = Field(..., description="Model type used: 'cnn', 'yolo', or 'classic'")

    total_count: int = Field(..., description="Total number of colonies detected")
    class_counts: list[ClassCount] = Field(..., description="Breakdown by class")
    processed_image: str = Field(..., description="Base64 encoded processed image")
    annotated_image: Optional[str] = Field(
        None, description="Base64 image with bounding boxes"
    )
    heatmap_image: Optional[str] = Field(
        None, description="Base64 heatmap overlay"
    )
    detections: Optional[list[Detection]] = Field(
        None, description="List of bounding boxes"
    )
    error: Optional[str] = Field(None, description="Error message if failed")
