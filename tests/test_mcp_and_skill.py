"""Offline tests for MCP server tools and skill/MCP bundle validation."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import cv2

from core.mcp_server import (
    count_colonies_classic_tool,
    create_mcp_server,
    detect_petri_dish_tool,
    list_supported_classes_tool,
    preprocess_plate_tool,
    validate_yolo_labels_tool,
)
from tests.conftest import REPO_ROOT, make_synthetic_plate


def test_mcp_tool_functions_and_server_registration(tmp_path: Path):
    plate = make_synthetic_plate(colonies=5, seed=91)
    img_path = tmp_path / "plate.png"
    cv2.imwrite(str(img_path), plate)

    dish_res = detect_petri_dish_tool(str(img_path))
    assert dish_res["detected"] is True

    cnt_res = count_colonies_classic_tool(str(img_path), include_boxes=True)
    assert cnt_res["total_count"] == 5
    assert len(cnt_res["detections"]) == 5

    prep_res = preprocess_plate_tool(str(img_path), output_dir=str(tmp_path / "out"), save=True)
    assert prep_res["status"] == "success"
    assert (tmp_path / "out" / "plate_processed.png").is_file()

    lbl_path = tmp_path / "lbl.txt"
    lbl_path.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    assert validate_yolo_labels_tool(str(lbl_path))["valid"] is True

    classes_res = list_supported_classes_tool()
    assert classes_res["num_classes"] == 7

    server = create_mcp_server()
    assert server.name == "bacterial-colony-counter"


def test_skill_and_mcp_metadata_validator_passes():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "validate_skill.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
