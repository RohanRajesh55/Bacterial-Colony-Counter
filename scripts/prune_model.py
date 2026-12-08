"""Apply global L1 unstructured pruning to Conv2d layers of a YOLO checkpoint."""

import argparse
from pathlib import Path

import torch
import torch.nn.utils.prune as prune


def prune_model(model_path: Path, output_path: Path, amount: float = 0.25) -> int:
    if not model_path.is_file():
        print(f"Error: Model not found: {model_path}")
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Loading {model_path} for pruning (amount={amount:.2f})...")

    try:
        from ultralytics import YOLO

        yolo_model = YOLO(str(model_path))
        model = yolo_model.model

        parameters_to_prune = [
            (module, "weight")
            for _, module in model.named_modules()
            if isinstance(module, torch.nn.Conv2d)
        ]

        prune.global_unstructured(
            parameters_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=amount,
        )

        for module, name in parameters_to_prune:
            prune.remove(module, name)

        updated_ckpt = yolo_model.ckpt
        updated_ckpt["model"] = model
        torch.save(updated_ckpt, output_path)
        print(f"Saved pruned model to {output_path}")

        zero_count = 0
        total_count = 0
        for _, module in model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                w = module.weight.data
                zero_count += int(torch.sum(w == 0).item())
                total_count += w.nelement()

        if total_count > 0:
            print(f"Global Sparsity: {100.0 * zero_count / total_count:.2f}%")
        return 0
    except Exception as exc:
        print(f"Pruning failed: {exc}")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Prune Conv2d layers in a YOLOv8 checkpoint.")
    parser.add_argument("--model", type=Path, default=Path("best.pt"), help="Input .pt model")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("exported_models/pruned.pt"),
        help="Output .pt path",
    )
    parser.add_argument("--amount", type=float, default=0.25, help="Sparsity fraction (0-1)")
    args = parser.parse_args()
    return prune_model(args.model, args.output, amount=args.amount)


if __name__ == "__main__":
    raise SystemExit(main())
