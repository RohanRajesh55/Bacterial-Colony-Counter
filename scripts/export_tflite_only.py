"""Export an FP16 TFLite model from an FP32 YOLOv8 .pt checkpoint."""

import argparse
import os
from pathlib import Path
import shutil


def export_tflite(model_path: Path, output_dir: Path, imgsz: int = 832) -> int:
    if not model_path.is_file():
        print(f"Error: Model not found: {model_path}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO

    tmp = output_dir / "_tfl_src.pt"
    shutil.copy2(model_path, tmp)

    try:
        model = YOLO(str(tmp))
        model.export(format="tflite", half=True, imgsz=imgsz)

        tflite_found = next(output_dir.rglob("*.tflite"), None)
        if tflite_found is not None:
            dst = output_dir / f"{model_path.stem}_fp16.tflite"
            shutil.copy2(tflite_found, dst)
            print(f"TFLite saved: {dst} ({dst.stat().st_size / 1024 / 1024:.2f} MB)")
            return 0

        print("No .tflite file was produced.")
        return 1
    finally:
        for item in output_dir.iterdir():
            if item.name.startswith("_tfl"):
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                elif item.suffix != ".tflite":
                    os.remove(item)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLO .pt weights to FP16 TFLite.")
    parser.add_argument("--model", type=Path, required=True, help="Source FP32 .pt path")
    parser.add_argument("--output-dir", type=Path, default=Path("exported_models"), help="Output directory")
    parser.add_argument("--imgsz", type=int, default=832, help="Export image size")
    args = parser.parse_args()
    return export_tflite(args.model, args.output_dir, imgsz=args.imgsz)


if __name__ == "__main__":
    raise SystemExit(main())
