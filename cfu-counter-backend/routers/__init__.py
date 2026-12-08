from .admin import router as admin_router
from .feedback import router as feedback_router
from .history import router as history_router
from .predict import router as predict_router
from .reports import router as reports_router

__all__ = [
    "admin_router",
    "feedback_router",
    "history_router",
    "predict_router",
    "reports_router",
]
