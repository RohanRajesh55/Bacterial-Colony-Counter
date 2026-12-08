# Offline Evaluation Scorecard

- **Generated:** `2026-12-08T16:16:57.630447+00:00`
- **Status:** PASS
- **Cases:** 10

## Summary Metrics

| Metric | Value |
| --- | --- |
| Count MAE | 0.0000 |
| Count RMSE | 0.0000 |
| Exact Match Rate | 100.0% |
| Within +/-1 Colony Rate | 100.0% |
| Within +/-2 Colonies Rate | 100.0% |
| Dish Detection Accuracy | 100.0% |
| Preprocessing Success Rate | 100.0% |
| Negative False Positive Rate | 0.0% |
| Runtime Failure Rate | 0.0% |
| Mean Pipeline Latency | 58.41 ms |

## Per-Case Breakdown

| Case ID | Category | Dish Method | Expected | Predicted | Abs Error | Latency (ms) | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `centered_sparse_bright` | standard | `contour_ellipse` | 12 | 12 | 0 | 69.07 | PASS |
| `dense_bright_plate` | density | `contour_ellipse` | 40 | 40 | 0 | 52.73 | PASS |
| `light_agar_dark_colonies` | polarity | `contour_ellipse` | 15 | 15 | 0 | 49.59 | PASS |
| `off_center_tilted_dish` | geometry | `contour_ellipse` | 10 | 10 | 0 | 47.91 | PASS |
| `touching_colony_pairs` | segmentation | `contour_ellipse` | 12 | 12 | 0 | 52.46 | PASS |
| `uneven_illumination_gradient` | lighting | `contour_ellipse` | 14 | 14 | 0 | 52.11 | PASS |
| `rim_glare_artifact` | artifact | `contour_ellipse` | 8 | 8 | 0 | 52.04 | PASS |
| `sterile_empty_plate` | negative | `contour_ellipse` | 0 | 0 | 0 | 48.49 | PASS |
| `low_contrast_subtle` | lighting | `contour_ellipse` | 10 | 10 | 0 | 53.67 | PASS |
| `non_dish_noise_negative` | negative | `color_segmentation` | 0 | 0 | 0 | 106.07 | PASS |
