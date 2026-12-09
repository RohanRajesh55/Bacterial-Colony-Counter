"""
Application configuration using Pydantic Settings.
Supports environment variables and .env files.
"""

from functools import lru_cache
import json
from pathlib import Path
from typing import Annotated, Any, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Settings
    app_name: str = "Bacterial Colony Counter"
    debug: bool = False
    database_url: str = "sqlite:///./app.db"
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"]
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [item.strip() for item in raw.split(",") if item.strip()]
        return value

    # Admin authentication (must be explicitly configured to enable admin routes)
    admin_password: Optional[str] = None
    admin_token_ttl_seconds: int = 3600

    # Rate Limiting
    rate_limit_rpm: int = 60
    admin_login_rate_limit_rpm: int = 10

    # Storage paths (relative to backend working directory)
    feedback_dir: Path = Path("feedback_data")
    retraining_dir: Path = Path("data/retraining")

    # Model Paths (relative to backend working directory)
    cnn_model_path: Path = Path("models/cnn/final_best.pth")
    cnn_num_conv_blocks: int = 8
    cnn_calibration_factor: float = 1.0
    yolo_model_path: Path = Path("models/yolo/best.pt")

    # Inference Settings
    device: str = "cpu"  # "cpu" or "cuda"
    yolo_conf_threshold: float = 0.40
    yolo_img_size: int = 1024

    # Image Settings
    max_image_size_mb: int = 10
    allowed_extensions: set[str] = Field(default_factory=lambda: {"jpg", "jpeg", "png", "webp"})

    # Class names for bacterial colonies
    class_names: list[str] = Field(
        default_factory=lambda: [
            "B.subtilis",
            "C.albicans",
            "Contamination",
            "Defect",
            "E.coli",
            "P.aeruginosa",
            "S.aureus",
        ]
    )


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance."""
    return Settings()
