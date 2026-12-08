"""
Lightweight MCP server exposing deterministic Bacterial Colony Counter tools.

Works offline with zero ML weight files required and supports both `mcp` 2.x
(`MCPServer`) and `mcp` 1.x (`FastMCP`).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import cv2

from core import __version__
from core.counter import ClassicalColonyCounter, DEFAULT_CLASSES, validate_yolo_labels
from core.detector import PetriDishDetector
from core.preprocessing import PreprocessingPipeline


def detect_petri_dish_tool(image_path: str, padding_ratio: float = 0.02) -> dict[str, Any]:
    """Detect petri dish geometry and isolation confidence from an image file."""
    path = Path(image_path)
    if not path.is_file():
        return {"detected": False, "error": f"Image file not found: {path}"}

    img = cv2.imread(str(path))
    if img is None:
        return {"detected": False, "error": f"Could not decode image: {path}"}

    detector = PetriDishDetector(padding_ratio=padding_ratio)
    result = detector.detect(img)
    return {
        "detected": bool(result["detected"]),
        "method": str(result["method"]),
        "confidence": round(float(result["confidence"]), 4),
        "center": [int(result["center"][0]), int(result["center"][1])],
        "radius": int(result["radius"]) if result["radius"] is not None else None,
        "axes": [float(a) for a in result["axes"]] if result["axes"] is not None else None,
        "angle": round(float(result["angle"]), 2),
        "image_shape": [int(img.shape[0]), int(img.shape[1])],
    }


def count_colonies_classic_tool(
    image_path: str,
    min_area: int = 12,
    max_area: int = 12000,
    min_circularity: float = 0.35,
    include_boxes: bool = False,
) -> dict[str, Any]:
    """Count bacterial colonies on a plate image using deterministic classical CV."""
    path = Path(image_path)
    if not path.is_file():
        return {"total_count": 0, "error": f"Image file not found: {path}"}

    img = cv2.imread(str(path))
    if img is None:
        return {"total_count": 0, "error": f"Could not decode image: {path}"}

    counter = ClassicalColonyCounter(
        min_area=min_area,
        max_area=max_area,
        min_circularity=min_circularity,
    )
    result = counter.count(img, draw_boxes=False)
    return {
        "total_count": int(result["total_count"]),
        "dish_detected": bool(result["dish_detected"]),
        "dish_method": str(result["dish_method"]),
        "dish_confidence": round(float(result["dish_confidence"]), 4),
        "detections": result["detections"] if include_boxes else len(result["detections"]),
    }


def preprocess_plate_tool(
    image_path: str,
    output_dir: str = "processed_output",
    save: bool = False,
) -> dict[str, Any]:
    """Run LAB/CLAHE normalization and petri dish masking on an image."""
    path = Path(image_path)
    if not path.is_file():
        return {"status": "failed", "error": f"Image file not found: {path}"}

    pipeline = PreprocessingPipeline(output_dir=output_dir)
    if save:
        res = pipeline.process_single(path, save=True)
        if "error" in res:
            return {"status": "failed", "error": res["error"]}
        return {
            "status": "success",
            "filename": res["filename"],
            "dish_detected": bool(res["dish_detected"]),
            "dish_center": list(res["dish_center"]) if res["dish_center"] else None,
            "dish_radius": int(res["dish_radius"]) if res["dish_radius"] else None,
            "output_dir": str(Path(output_dir)),
        }

    img = cv2.imread(str(path))
    if img is None:
        return {"status": "failed", "error": f"Could not decode image: {path}"}
    res = pipeline.process_image(img)
    return {
        "status": res["metadata"]["status"],
        "dish_detected": bool(res["dish_detected"]),
        "metadata": res["metadata"],
    }


def validate_yolo_labels_tool(label_path: str, num_classes: int = 7) -> dict[str, Any]:
    """Validate YOLO .txt label coordinates and class ID bounds."""
    return validate_yolo_labels(label_path, num_classes=num_classes)


def list_supported_classes_tool() -> dict[str, Any]:
    """Return the 7 AGAR microbial classes and their integer class IDs."""
    return {
        "num_classes": len(DEFAULT_CLASSES),
        "classes": [{"id": idx, "name": name} for idx, name in enumerate(DEFAULT_CLASSES)],
    }


def _import_server_cls() -> Any:
    try:
        mod = importlib.import_module("mcp.server.mcpserver")
        return getattr(mod, "MCPServer")
    except (ImportError, AttributeError):
        mod = importlib.import_module("mcp.server.fastmcp")
        return getattr(mod, "FastMCP")


def create_mcp_server() -> Any:
    """Create and register deterministic tools on an MCPServer / FastMCP instance."""
    server_cls = _import_server_cls()
    try:
        server = server_cls(
            "bacterial-colony-counter",
            version=__version__,
            description="Deterministic petri dish detection, CFU counting, and YOLO label validation.",
        )
    except TypeError:
        server = server_cls("bacterial-colony-counter")

    server.tool()(detect_petri_dish_tool)
    server.tool()(count_colonies_classic_tool)
    server.tool()(preprocess_plate_tool)
    server.tool()(validate_yolo_labels_tool)
    server.tool()(list_supported_classes_tool)
    return server


def main() -> int:
    server = create_mcp_server()
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
