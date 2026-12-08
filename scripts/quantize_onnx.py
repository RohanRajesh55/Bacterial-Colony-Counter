"""Quantize an FP32 ONNX model to dynamic INT8 ONNX using onnxruntime."""

import argparse
from pathlib import Path


def quantize(input_path: Path, output_path: Path) -> int:
    if not input_path.is_file():
        print(f"Error: Input ONNX model not found: {input_path}")
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Quantizing {input_path} -> {output_path}...")
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=str(input_path),
            model_output=str(output_path),
            weight_type=QuantType.QUInt8,
        )
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"Success! Saved {output_path} ({size_mb:.2f} MB)")
        return 0
    except Exception as exc:
        print(f"Failed: {exc}")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Dynamic INT8 quantization for ONNX models.")
    parser.add_argument("--input", type=Path, required=True, help="Input FP32 ONNX model path")
    parser.add_argument("--output", type=Path, required=True, help="Output INT8 ONNX model path")
    args = parser.parse_args()
    return quantize(args.input, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
