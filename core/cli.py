"""Unified CLI for Bacterial Colony Counter core preprocessing, dish detection, and counting."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Sequence

import cv2

from core import __version__
from core.counter import ClassicalColonyCounter, DEFAULT_CLASSES, validate_yolo_labels
from core.detector import PetriDishDetector
from core.preprocessing import PreprocessingPipeline


def _cmd_info(_args: argparse.Namespace) -> int:
    info = {
        "name": "bacterial-colony-counter",
        "version": __version__,
        "classes": list(DEFAULT_CLASSES),
        "num_classes": len(DEFAULT_CLASSES),
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_detect_dish(args: argparse.Namespace) -> int:
    img = cv2.imread(str(args.image))
    if img is None:
        print(json.dumps({"error": f"Unable to read image: {args.image}"}), file=sys.stderr)
        return 1

    detector = PetriDishDetector(padding_ratio=args.padding)
    result = detector.detect(img)
    payload = {
        "detected": bool(result["detected"]),
        "method": result["method"],
        "confidence": round(float(result["confidence"]), 4),
        "center": list(result["center"]),
        "radius": int(result["radius"]) if result["radius"] is not None else None,
        "axes": list(result["axes"]) if result["axes"] is not None else None,
        "angle": round(float(result["angle"]), 2),
        "image_shape": list(img.shape[:2]),
    }

    if args.output_mask:
        out_path = Path(args.output_mask)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), result["mask"])
        payload["mask_path"] = str(out_path)

    print(json.dumps(payload, indent=2))
    return 0


def _cmd_count(args: argparse.Namespace) -> int:
    img = cv2.imread(str(args.image))
    if img is None:
        print(json.dumps({"error": f"Unable to read image: {args.image}"}), file=sys.stderr)
        return 1

    counter = ClassicalColonyCounter(
        min_area=args.min_area,
        max_area=args.max_area,
        min_circularity=args.min_circularity,
    )
    res = counter.count(img, draw_boxes=bool(args.output_image))

    if args.output_image and res["annotated_image"] is not None:
        out_path = Path(args.output_image)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), res["annotated_image"])

    payload = {
        "total_count": res["total_count"],
        "dish_detected": res["dish_detected"],
        "dish_method": res["dish_method"],
        "dish_confidence": round(res["dish_confidence"], 4),
        "detections": res["detections"] if args.include_boxes else len(res["detections"]),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_preprocess(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    pipeline = PreprocessingPipeline(
        output_dir=args.output,
        config={"save_intermediate": args.debug},
    )

    if input_path.is_file():
        res = pipeline.process_single(input_path, save=True)
        if "error" in res:
            print(json.dumps({"error": res["error"]}), file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "filename": res["filename"],
                    "dish_detected": res["dish_detected"],
                    "dish_center": res["dish_center"],
                    "dish_radius": res["dish_radius"],
                    "output_dir": str(args.output),
                },
                indent=2,
            )
        )
        return 0

    if input_path.is_dir():
        processed = pipeline.process_directory(input_path, num_workers=args.workers)
        print(
            json.dumps(
                {
                    "processed_count": len(processed),
                    "output_dir": str(args.output),
                },
                indent=2,
            )
        )
        return 0

    print(json.dumps({"error": f"Input path not found: {input_path}"}), file=sys.stderr)
    return 1


def _cmd_validate_labels(args: argparse.Namespace) -> int:
    report = validate_yolo_labels(args.label_file, num_classes=args.num_classes)
    print(json.dumps(report, indent=2))
    return 0 if report["valid"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colony-counter",
        description="Bacterial Colony Counter CLI for dish isolation, preprocessing, and offline CFU counting.",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")

    subparsers = parser.add_subparsers(dest="command", required=True)

    info_p = subparsers.add_parser("info", help="Print package version and supported classes")
    info_p.set_defaults(func=_cmd_info)

    dish_p = subparsers.add_parser("detect-dish", help="Detect petri dish boundary in an image")
    dish_p.add_argument("image", help="Path to petri dish image")
    dish_p.add_argument("--padding", type=float, default=0.02, help="Mask padding ratio")
    dish_p.add_argument("--output-mask", help="Optional path to save binary dish mask")
    dish_p.set_defaults(func=_cmd_detect_dish)

    cnt_p = subparsers.add_parser("count", help="Count colonies using classical OpenCV baseline")
    cnt_p.add_argument("image", help="Path to petri dish image")
    cnt_p.add_argument("--min-area", type=int, default=12, help="Minimum colony contour area (px)")
    cnt_p.add_argument("--max-area", type=int, default=12000, help="Maximum colony contour area (px)")
    cnt_p.add_argument(
        "--min-circularity", type=float, default=0.35, help="Minimum contour circularity"
    )
    cnt_p.add_argument("--output-image", help="Optional path to save annotated image")
    cnt_p.add_argument(
        "--include-boxes", action="store_true", help="Include per-colony bounding boxes in JSON"
    )
    cnt_p.set_defaults(func=_cmd_count)

    prep_p = subparsers.add_parser("preprocess", help="Preprocess an image or directory of images")
    prep_p.add_argument("input", help="Input image file or directory")
    prep_p.add_argument("--output", "-o", default="processed_output", help="Output directory")
    prep_p.add_argument("--workers", "-w", type=int, default=4, help="Parallel worker count")
    prep_p.add_argument("--debug", action="store_true", help="Save intermediate binary/tophat outputs")
    prep_p.set_defaults(func=_cmd_preprocess)

    val_p = subparsers.add_parser("validate-labels", help="Validate a YOLO .txt annotation file")
    val_p.add_argument("label_file", help="Path to YOLO label .txt file")
    val_p.add_argument("--num-classes", type=int, default=len(DEFAULT_CLASSES), help="Expected classes")
    val_p.set_defaults(func=_cmd_validate_labels)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
