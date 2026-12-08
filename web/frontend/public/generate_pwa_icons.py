"""Generate PWA icon variants from public/logo.jpeg."""

from pathlib import Path
import sys
from PIL import Image


def main() -> int:
    output_dir = Path(__file__).resolve().parent
    source_path = output_dir / "logo.jpeg"

    if not source_path.exists():
        print(f"Error: Source file {source_path} not found.", file=sys.stderr)
        return 1

    img = Image.open(source_path)

    sizes = [
        (192, 192, "pwa-192x192.png"),
        (512, 512, "pwa-512x512.png"),
        (180, 180, "apple-touch-icon.png"),
    ]

    for w, h, name in sizes:
        resized_img = img.resize((w, h), Image.Resampling.LANCZOS)
        resized_img.save(output_dir / name)
        print(f"Generated {name}")

    img.save(
        output_dir / "favicon.ico",
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64)],
    )
    print("Generated favicon.ico")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
