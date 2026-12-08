---
name: colony-counter
description: Deterministic petri dish detection, lighting normalization, offline OpenCV CFU colony counting, and AGAR/YOLO annotation validation via CLI or MCP.
license: MIT
---

# Colony Counter Skill

Use this skill when working with petri dish images, bacterial colony forming unit (CFU) counting, AGAR dataset preprocessing, or YOLO label verification using the `bacterial-colony-counter` toolkit.

## Capabilities

1. **Petri dish boundary detection** (`detect-dish` / `detect_petri_dish_tool`)
   - Three-stage cascade: Canny contour ellipse fitting -> adaptive Hough circle transform -> LAB color segmentation fallback.
   - Handles circular plates, tilted elliptical perspectives, dark agar, and cream/light agar.
2. **Offline CFU counting** (`count` / `count_colonies_classic_tool`)
   - Weight-free OpenCV baseline using LAB L-channel Top-Hat/Black-Hat enhancement, noise-floor SNR gating, and watershed peak splitting for touching colonies.
3. **Plate lighting normalization & batch preprocessing** (`preprocess` / `preprocess_plate_tool`)
   - Isolates the petri dish, suppresses rim reflections, and enhances colony contrast with CLAHE.
4. **YOLO dataset label verification** (`validate-labels` / `validate_yolo_labels_tool`)
   - Checks AGAR 7-class bounds (`0..6`) and normalized `[0, 1]` bounding boxes.

## CLI Workflow

```bash
# Inspect version and supported AGAR classes
colony-counter info

# Detect petri dish boundary and export binary mask
colony-counter detect-dish plate.jpg --output-mask mask.png

# Count colonies offline (returns JSON with optional bounding boxes)
colony-counter count plate.jpg --include-boxes --output-image annotated.png

# Preprocess a single image or directory of images
colony-counter preprocess raw_plates/ --output processed_output --workers 4

# Validate YOLO annotation labels
colony-counter validate-labels labels/plate_001.txt
```

## MCP Server

Start the stdio MCP server when running with `mcp` installed:

```bash
colony-counter-mcp
```

Exposed tools:
- `detect_petri_dish_tool(image_path, padding_ratio=0.02)`
- `count_colonies_classic_tool(image_path, min_area=12, max_area=12000, min_circularity=0.35, include_boxes=False)`
- `preprocess_plate_tool(image_path, output_dir="processed_output", save=False)`
- `validate_yolo_labels_tool(label_path, num_classes=7)`
- `list_supported_classes_tool()`

## Supported AGAR Classes

| ID | Class Name |
| --- | --- |
| 0 | `B.subtilis` |
| 1 | `C.albicans` |
| 2 | `Contamination` |
| 3 | `Defect` |
| 4 | `E.coli` |
| 5 | `P.aeruginosa` |
| 6 | `S.aureus` |

## Limitations

- The classical OpenCV counter (`count` / `classic`) counts total colony blobs without species classification; species classification requires trained YOLOv8 (`.pt`) or multi-task CNN (`.pth`) weights via the web API or training/eval scripts.
- Very dense confluent lawns (>50% plate coverage) require tiled YOLOv8 inference rather than morphological Top-Hat filtering.
