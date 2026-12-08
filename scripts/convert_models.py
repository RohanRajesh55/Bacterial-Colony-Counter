"""Export PyTorch YOLO weights to TorchScript, FP16 ONNX, and dynamic INT8 ONNX."""

import argparse
import os
from pathlib import Path
import shutil
import time


def convert_models(model_path: Path, output_dir: Path) -> int:
    from ultralytics import YOLO

    if not model_path.is_file():
        print(f"Error: Model file not found: {model_path}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading original model from {model_path}...")
    try:
        model = YOLO(str(model_path))
    except Exception as exc:
        print(f"Error loading YOLO model: {exc}")
        return 1

    baseline_path = output_dir / f"{model_path.stem}_original.pt"
    shutil.copy2(model_path, baseline_path)
    print(f"Saved Original: {baseline_path}")

    print("Converting to TorchScript (FP32)...")
    try:
        fs_file = model.export(format="torchscript", half=False, optimize=False, int8=False)
        if isinstance(fs_file, str) and os.path.exists(fs_file):
            dest = output_dir / f"{model_path.stem}_torchscript.pt"
            for _ in range(3):
                try:
                    if dest.exists():
                        dest.unlink()
                    shutil.move(fs_file, dest)
                    print(f"Saved TorchScript: {dest}")
                    break
                except PermissionError:
                    time.sleep(1)
    except Exception as exc:
        print(f"Error creating TorchScript: {exc}")

    print("Converting to ONNX (FP16)...")
    try:
        onnx_file = model.export(format="onnx", half=True, dynamic=True, simplify=False)
        if isinstance(onnx_file, str) and os.path.exists(onnx_file):
            dest = output_dir / f"{model_path.stem}_fp16.onnx"
            if dest.exists():
                dest.unlink()
            shutil.move(onnx_file, dest)
            print(f"Saved ONNX FP16: {dest}")
    except Exception as exc:
        print(f"Error creating ONNX FP16: {exc}")

    print("Converting to INT8 (ONNX Dynamic)...")
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        onnx_fp32 = model.export(format="onnx", half=False, dynamic=True)
        if isinstance(onnx_fp32, str) and os.path.exists(onnx_fp32):
            onnx_fp32_path = output_dir / f"{model_path.stem}_fp32_temp.onnx"
            if onnx_fp32_path.exists():
                onnx_fp32_path.unlink()
            shutil.move(onnx_fp32, onnx_fp32_path)

            onnx_int8_path = output_dir / f"{model_path.stem}_int8_dynamic.onnx"
            quantize_dynamic(
                str(onnx_fp32_path),
                str(onnx_int8_path),
                weight_type=QuantType.QUInt8,
            )
            print(f"Saved ONNX INT8 (Dynamic): {onnx_int8_path}")
            if onnx_fp32_path.exists():
                onnx_fp32_path.unlink()
    except ImportError:
        print("onnxruntime not installed. Skipping INT8 ONNX.")
    except Exception as exc:
        print(f"Error creating INT8 ONNX: {exc}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert YOLO weights to edge formats.")
    parser.add_argument("--model", type=Path, default=Path("best.pt"), help="Path to YOLO .pt model")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("exported_models"), help="Output directory"
    )
    args = parser.parse_args()
    return convert_models(args.model, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
