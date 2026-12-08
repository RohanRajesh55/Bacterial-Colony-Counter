"""Offline unit tests for core preprocessing, dish detector, colony counter, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.cli import main as cli_main
from core.counter import ClassicalColonyCounter, validate_yolo_labels
from core.detector import PetriDishDetector
from core.preprocessing import PreprocessingPipeline, ensure_bgr_uint8
from tests.conftest import make_synthetic_plate


def test_ensure_bgr_uint8_variants():
    gray = np.full((120, 120), 128, dtype=np.uint8)
    assert ensure_bgr_uint8(gray).shape == (120, 120, 3)

    bgra = np.full((120, 120, 4), 200, dtype=np.uint8)
    assert ensure_bgr_uint8(bgra).shape == (120, 120, 3)

    flt = np.full((120, 120, 3), 0.5, dtype=np.float32)
    out = ensure_bgr_uint8(flt)
    assert out.dtype == np.uint8
    assert out[0, 0, 0] in (127, 128)

    with pytest.raises(ValueError):
        ensure_bgr_uint8(np.array([], dtype=np.uint8))


def test_preprocessing_pipeline_lazy_dir_and_in_memory(tmp_path: Path):
    out_dir = tmp_path / "never_created"
    pipeline = PreprocessingPipeline(output_dir=out_dir)
    # __init__ must not mutate filesystem before saving outputs
    assert not out_dir.exists()

    plate = make_synthetic_plate(colonies=6)
    res = pipeline.process_image(plate)
    assert res["metadata"]["status"] == "success"
    assert res["dish_detected"] is True
    assert res["processed"].shape == plate.shape
    assert not out_dir.exists()

    # Invalid input yields graceful failure metadata
    bad = pipeline.process_image(np.array([], dtype=np.uint8))
    assert bad["metadata"]["status"] == "failed"
    assert bad["processed"] is None


def test_preprocessing_pipeline_directory_and_failures(tmp_path: Path):
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    in_dir.mkdir()

    plate = make_synthetic_plate(colonies=4)
    cv2.imwrite(str(in_dir / "plate1.jpg"), plate)
    (in_dir / "corrupt.jpg").write_bytes(b"not-an-image")

    pipeline = PreprocessingPipeline(output_dir=out_dir)
    processed = pipeline.process_directory(in_dir, num_workers=1)
    assert len(processed) == 1
    assert processed[0]["filename"] == "plate1.jpg"
    assert (out_dir / "plate1_processed.png").is_file()
    assert pipeline.failure_log_path.is_file()
    assert "corrupt.jpg" in pipeline.failure_log_path.read_text(encoding="utf-8")


def test_generate_markers_handles_empty_binary():
    pipeline = PreprocessingPipeline()
    empty = np.zeros((100, 100), dtype=np.uint8)
    markers, dist = pipeline.generate_markers(empty)
    assert markers.shape == (100, 100)
    assert float(np.max(dist)) == 0.0


def test_petri_dish_detector_handles_flat_and_tilted_images():
    detector = PetriDishDetector(padding_ratio=0.02)

    # Flat solid image previously caused ZeroDivisionError / NaN confidence in Sobel normalization
    solid = np.full((300, 300, 3), 120, dtype=np.uint8)
    flat_res = detector.detect(solid)
    assert np.isfinite(flat_res["confidence"])

    # Tilted elliptical plate keeps orientation after fitEllipse fix
    tilted = make_synthetic_plate(
        size=(600, 800), center=(500, 280), axes=(210, 150), angle=25.0, colonies=5
    )
    tilted_res = detector.detect(tilted)
    assert tilted_res["detected"] is True
    assert abs(tilted_res["center"][0] - 500) < 20
    assert abs(tilted_res["center"][1] - 280) < 20


def test_classical_colony_counter_variants():
    counter = ClassicalColonyCounter()

    # Sterile empty plate -> 0
    empty_plate = make_synthetic_plate(colonies=0, seed=11)
    assert counter.count(empty_plate)["total_count"] == 0

    # Dark agar with 9 colonies
    dark_plate = make_synthetic_plate(colonies=9, seed=12, light_agar=False)
    res_dark = counter.count(dark_plate, draw_boxes=True)
    assert res_dark["total_count"] == 9
    assert res_dark["annotated_image"] is not None

    # Light agar with 7 dark colonies
    light_plate = make_synthetic_plate(colonies=7, seed=13, light_agar=True)
    res_light = counter.count(light_plate)
    assert res_light["total_count"] == 7


def test_validate_yolo_labels(tmp_path: Path):
    valid_lbl = tmp_path / "valid.txt"
    valid_lbl.write_text("0 0.5 0.5 0.1 0.1\n4 0.25 0.75 0.05 0.08\n", encoding="utf-8")
    ok = validate_yolo_labels(valid_lbl)
    assert ok["valid"] is True
    assert ok["line_count"] == 2
    assert ok["class_counts"] == {0: 1, 4: 1}

    bad_lbl = tmp_path / "bad.txt"
    bad_lbl.write_text("99 1.5 0.5 0.0 0.1\n", encoding="utf-8")
    bad = validate_yolo_labels(bad_lbl)
    assert bad["valid"] is False
    assert len(bad["errors"]) >= 2


def test_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    plate = make_synthetic_plate(colonies=6, seed=21)
    img_path = tmp_path / "plate.png"
    cv2.imwrite(str(img_path), plate)

    assert cli_main(["info"]) == 0
    info_out = json.loads(capsys.readouterr().out)
    assert info_out["num_classes"] == 7

    mask_path = tmp_path / "mask.png"
    assert cli_main(["detect-dish", str(img_path), "--output-mask", str(mask_path)]) == 0
    dish_out = json.loads(capsys.readouterr().out)
    assert dish_out["detected"] is True
    assert mask_path.is_file()

    annot_path = tmp_path / "counted.png"
    assert (
        cli_main(
            [
                "count",
                str(img_path),
                "--include-boxes",
                "--output-image",
                str(annot_path),
            ]
        )
        == 0
    )
    count_out = json.loads(capsys.readouterr().out)
    assert count_out["total_count"] == 6
    assert len(count_out["detections"]) == 6
    assert annot_path.is_file()

    prep_dir = tmp_path / "prep_out"
    assert cli_main(["preprocess", str(img_path), "--output", str(prep_dir)]) == 0
    prep_out = json.loads(capsys.readouterr().out)
    assert prep_out["dish_detected"] is True

    lbl_path = tmp_path / "lbl.txt"
    lbl_path.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    assert cli_main(["validate-labels", str(lbl_path)]) == 0
    _ = capsys.readouterr()

    lbl_path.write_text("bad line\n", encoding="utf-8")
    assert cli_main(["validate-labels", str(lbl_path)]) == 1
