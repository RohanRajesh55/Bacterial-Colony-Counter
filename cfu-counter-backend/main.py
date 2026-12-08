"""
Bacterial Colony Counter - FastAPI Backend
Main application entry point with model initialization and database setup.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import get_settings
from database import init_db
from routers import (
    admin_router,
    feedback_router,
    history_router,
    predict_router,
    reports_router,
)
from routers.predict import get_loaded_models, set_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database schema and load optional ML weights at startup."""
    settings = get_settings()
    init_db()

    logger.info("=" * 50)
    logger.info("Starting Bacterial Colony Counter API")
    logger.info("=" * 50)

    cnn_model = None
    yolo_model = None

    cnn_path = Path(settings.cnn_model_path)
    if cnn_path.exists():
        try:
            from models.cnn_model import CNNModel

            cnn_model = CNNModel(
                model_path=str(cnn_path),
                class_names=settings.class_names,
                device=settings.device,
                config={"num_conv_blocks": settings.cnn_num_conv_blocks},
            )
            cnn_model.warmup()
            logger.info("CNN model loaded from %s", cnn_path)
        except Exception as exc:
            logger.warning("Failed to load CNN model: %s", exc)
    else:
        logger.warning("CNN weights not found at %s (classic fallback remains active)", cnn_path)

    yolo_path = Path(settings.yolo_model_path)
    if yolo_path.exists():
        try:
            from models.yolo_model import YOLOModel

            yolo_model = YOLOModel(
                model_path=str(yolo_path),
                class_names=settings.class_names,
                conf_threshold=settings.yolo_conf_threshold,
                img_size=settings.yolo_img_size,
                device=settings.device,
            )
            yolo_model.warmup()
            logger.info("YOLO model loaded from %s", yolo_path)
        except Exception as exc:
            logger.warning("Failed to load YOLO model: %s", exc)
    else:
        logger.warning("YOLO weights not found at %s (classic fallback remains active)", yolo_path)

    set_models(cnn_model, yolo_model)
    logger.info("API Ready!")
    yield
    logger.info("Shutting down...")


settings = get_settings()
allow_wildcard_cors = "*" in settings.cors_origins

app = FastAPI(
    title="Bacterial Colony Counter API",
    description=(
        "Upload petri dish images to detect and count bacterial colonies using YOLOv8, "
        "CNN regression, or the offline classical computer-vision baseline."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=not allow_wildcard_cors,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict_router)
app.include_router(feedback_router)
app.include_router(history_router)
app.include_router(reports_router)
app.include_router(admin_router)


@app.get("/", tags=["Health"])
async def root():
    """API root endpoint."""
    return {
        "message": "Bacterial Colony Counter API",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint reporting loaded model availability."""
    current_settings = get_settings()
    cnn_loaded, yolo_loaded = get_loaded_models()

    if cnn_loaded is not None:
        cnn_status = "loaded"
    elif Path(current_settings.cnn_model_path).exists():
        cnn_status = "not_loaded"
    else:
        cnn_status = "not found"

    if yolo_loaded is not None:
        yolo_status = "loaded"
    elif Path(current_settings.yolo_model_path).exists():
        yolo_status = "not_loaded"
    else:
        yolo_status = "not found"

    return {
        "status": "healthy",
        "models": {
            "cnn": cnn_status,
            "yolo": yolo_status,
            "classic": "loaded",
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
