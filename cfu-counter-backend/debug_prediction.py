"""CLI helper for debugging YOLO / Classic inference on a local petri dish image."""

import argparse
from pathlib import Path
import sys

import cv2

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import get_settings  # noqa: E402
from models.yolo_model import YOLOModel  # noqa: E402


def debug_image(image_path: Path, conf: float = 0.25) -> int:
    settings = get_settings()
    model_path = Path(settings.yolo_model_path)
    if not model_path.exists():
        print(f"Error: YOLO model not found at {model_path}", file=sys.stderr)
        return 1

    if not image_path.is_file():
        print(f"Error: Image not found at {image_path}", file=sys.stderr)
        return 1

    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Error: Failed to decode image: {image_path}", file=sys.stderr)
        return 1

    model = YOLOModel(
        model_path=str(model_path),
        class_names=settings.class_names,
        conf_threshold=conf,
        device=settings.device,
    )
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = model.predict(img_rgb, conf_threshold=conf, draw_boxes=False)
    print(f"Total Count: {result.get('total_count', 0)}")
    print(f"Class Counts: {result.get('class_counts', {})}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Debug prediction on a single petri dish image.")
    parser.add_argument("image", type=Path, help="Path to petri dish image")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    args = parser.parse_args()
    return debug_image(args.image, conf=args.conf)


if __name__ == "__main__":
    raise SystemExit(main())
