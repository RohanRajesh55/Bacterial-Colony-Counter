# Bacterial Colony Counter

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/RohanRajesh55/Bacterial-Colony-Counter/actions/workflows/ci.yml/badge.svg)](https://github.com/RohanRajesh55/Bacterial-Colony-Counter/actions/workflows/ci.yml)
[![Package Version](https://img.shields.io/badge/package-v1.0.0-blue)](pyproject.toml)
[![Release](https://img.shields.io/github/v/release/RohanRajesh55/Bacterial-Colony-Counter?include_prereleases)](https://github.com/RohanRajesh55/Bacterial-Colony-Counter/releases)
[![Good First Issues](https://img.shields.io/github/issues/RohanRajesh55/Bacterial-Colony-Counter/good%20first%20issue?label=good%20first%20issues)](https://github.com/RohanRajesh55/Bacterial-Colony-Counter/issues?q=is%3Aopen+label%3A%22good+first+issue%22)

An end-to-end platform for automated bacterial colony forming unit (CFU) detection, counting, species classification, and Raspberry Pi edge deployment using deterministic OpenCV vision, YOLOv8, and multi-task PyTorch CNNs.

## Why This Exists

Naive colony-counting scripts break quickly outside clean studio shots: dark vs. cream agar shifts intensity histograms, plastic dish rims trigger false-positive rings, uneven bench lighting washes out faint colonies, and research labs still need audit trails rather than raw terminal numbers.

This repository solves the full workflow in one place:

- **Illumination- & geometry-aware CV core (`core/`):** Three-stage petri dish isolation (ellipse contour fitting, adaptive Hough circles, LAB segmentation), LAB/CLAHE/Top-Hat lighting normalization, watershed peak splitting, and a zero-weight OpenCV counting baseline (`colony-counter` CLI + MCP server).
- **Dual deep-learning inference + offline fallback (`web/backend/` & `cfu-counter-backend/`):** FastAPI service supporting YOLOv8 bounding-box localization, multi-task `VanillaDeepCNN` regression + classification across 7 AGAR classes, and an offline `classic` baseline when weights are absent, backed by SQLite history, PDF reports, and an authenticated human-in-the-loop feedback/retraining queue.
- **Web & mobile interfaces (`web/frontend/`, `mobile/`):** React + Vite PWA with client-side bounding box overlays, density heatmaps, CSV/PDF export, an interactive YOLO annotation editor, and an Expo React Native camera app.
- **Edge compression & Pi thermal safety (`scripts/`):** Pruning, ONNX/TFLite export, INT8 quantization, and thermal-throttled Raspberry Pi benchmarking with per-image crash recovery.

## Quickstart

### 1. Python Library & CLI (Offline OpenCV Baseline)

```bash
git clone https://github.com/RohanRajesh55/Bacterial-Colony-Counter.git
cd Bacterial-Colony-Counter

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[backend,dev,mcp]"

# Inspect package info and supported classes
colony-counter info

# Count colonies offline on a plate image (zero model weights required)
colony-counter count path/to/plate.jpg --include-boxes --output-image annotated.png

# Isolate petri dish mask or preprocess a folder of raw images
colony-counter detect-dish path/to/plate.jpg --output-mask mask.png
colony-counter preprocess raw_images/ --output processed_output --workers 4
```

### 2. Local Web Dashboard (FastAPI + React)

1. **Start the FastAPI backend** (runs immediately with `classic` OpenCV mode; place trained weights at `web/backend/models/yolo/best.pt` or `web/backend/models/cnn/final_best.pth` to enable DL inference):

   ```bash
   cd web/backend
   cp .env.example .env
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

2. **Start the React Vite frontend:**

   ```bash
   cd web/frontend
   npm ci
   npm run dev
   ```

   Open `http://localhost:3000` (API docs at `http://localhost:8000/docs`).

### 3. Docker Compose & Cloud Deployment (Render + Cloudflare Workers)

```bash
cd web
docker compose up --build

# Or for Raspberry Pi 4/5 (ARM64, 640px inference, memory limits):
docker compose -f docker-compose.pi.yml up --build
```

For hosted deployment, use the root [render.yaml](render.yaml) Blueprint (weightless `classic` FastAPI service on Render) paired with `web/frontend` static assets on Cloudflare Workers (`VITE_API_URL=https://<your-backend>.onrender.com/api`). See [Integration & Hosting Guide](docs/INTEGRATION.md#7-cloud-hosting-cloudflare-workers--render--docker-hosts).

### 4. Model Training & Edge Compression (Optional `[ml]` / `[edge]` Extras)

```bash
pip install -e ".[ml,edge]"

# Train multi-task CNN (regression + 7-class classification)
python cnn/cnn_train.py --dataset_dir path/to/agar --results_dir results_refactored --epochs 60

# Train YOLOv8 detector
python yolo/yolo_train.py --config yolo/data.yaml --epochs 100 --imgsz 1024

# Prune, export to ONNX/TorchScript, or benchmark on Raspberry Pi
python scripts/prune_model.py --model best.pt --output exported_models/pruned.pt --amount 0.25
python scripts/convert_models.py --model best.pt --output-dir exported_models
python scripts/benchmark_pi_safe.py
```

## Architecture

```text
Bacterial-Colony-Counter/
├── core/                         # Installable CV library, CLI (`colony-counter`), and MCP server
│   ├── preprocessing.py          # LAB/CLAHE/Top-Hat normalization & watershed markers
│   ├── detector.py               # 3-stage PetriDishDetector (ellipse -> Hough -> LAB)
│   ├── counter.py                # ClassicalColonyCounter & YOLO label validator
│   ├── cli.py                    # CLI entrypoint
│   └── mcp_server.py             # Stdio MCP server for coding & lab agents
├── web/
│   ├── backend/                  # FastAPI API, SQLite history, PDF reports, admin/feedback queue
│   ├── frontend/                 # React 18 + Vite PWA dashboard & interactive YOLO annotator
│   ├── docker-compose.yml        # Standard container deployment
│   └── docker-compose.pi.yml     # Raspberry Pi ARM64 deployment
├── cfu-counter-backend/          # Hugging Face Spaces / Mobile backend deployment target
├── mobile/                       # Expo / React Native camera app
├── cnn/                          # Multi-task VanillaDeepCNN training & evaluation
├── yolo/                         # YOLOv8 preprocessing, training, evaluation, and data.yaml
├── scripts/                      # Model pruning, ONNX/TFLite export, Pi benchmarks, skill check
├── evals/                        # Reproducible 10-case offline benchmark suite & scorecards
├── skills/colony-counter/        # Portable Agent Skill bundle (SKILL.md)
├── tests/                        # Unit, FastAPI integration, parity, and eval regression tests
└── docs/INTEGRATION.md           # Full CLI, API, env var, and MCP integration reference
```

```mermaid
flowchart LR
    Input["Petri Dish Image"] --> Dish["PetriDishDetector (Ellipse / Hough / LAB)"]
    Dish --> Prep["PreprocessingPipeline (LAB + CLAHE + Top-Hat)"]
    Prep --> Classic["ClassicalColonyCounter (Offline CV)"]
    Prep --> YOLO["YOLOModel (Boxes + 7 Species)"]
    Prep --> CNN["CNNModel (Count + Species)"]
    Classic --> API["FastAPI / CLI / MCP"]
    YOLO --> API
    CNN --> API
    API --> Out["Counts, Heatmap, PDF Report, Feedback Retraining Queue"]
```

## Verified Offline Evaluation Snapshot

Running the deterministic synthetic regression harness (`python evals/run_evals.py --strict`, see [evals/results.md](evals/results.md)):

| Metric | Measured Result |
| --- | --- |
| Golden Scenarios Evaluated | 10 (sparse, dense, light agar, tilted ellipse, touching pairs, gradient, rim glare, empty, low-contrast, noise) |
| Count MAE / RMSE | `0.0000` / `0.0000` |
| Dish Detection Accuracy | `100.0%` |
| Exact Match Rate | `100.0%` |
| Negative False Positive Rate | `0.0%` |
| Mean Pipeline Latency | `58.65 ms` |

## Limitations & Scope Disclaimer

- **Research & educational software only:** This tool is not clinically validated or certified for medical diagnostics or regulated GMP release testing.
- **Model weights excluded:** Trained `.pt` / `.pth` / `.onnx` weights for the 7 AGAR classes (`B.subtilis`, `C.albicans`, `Contamination`, `Defect`, `E.coli`, `P.aeruginosa`, `S.aureus`) are excluded from git; users must train on the [AGAR dataset](https://agar.neurosys.com/) or provide compatible weights.
- **Classical CV baseline scope:** The weight-free `classic` counter counts total discrete colony blobs and resolves touching pairs via distance-transform peaks, but does not perform species classification and is not designed for confluent bacterial lawns.
- **Eval scope:** `evals/` validates deterministic synthetic optical/geometry edge cases offline; real-world plate accuracy depends on camera setup, agar media, and fine-tuned YOLO/CNN weights.
- **Single-instance admin state:** Admin bearer tokens and sliding-window rate limiters live in process memory (`VALID_TOKENS`); multi-worker deployments require an external shared store (e.g., Redis).

## Documentation & Contributing

- [Integration & API Guide](docs/INTEGRATION.md) — CLI flags, REST endpoints, environment variables, and MCP configuration.
- [Contributing Guide](CONTRIBUTING.md) — Local setup, architecture boundaries, and pre-PR verification commands.

## Citation

If you use the AGAR dataset or build upon this repository in academic work, please cite the original AGAR paper:

```bibtex
@misc{majchrowska2021agar,
  title={AGAR a microbial colony dataset for deep learning detection},
  author={Sylwia Majchrowska and Jaros{\l}aw Paw{\l}owski and Grzegorz Gu{\l}a and Tomasz Bonus and Agata Hanas and Adam Loch and Agnieszka Pawlak and Justyna Roszkowiak and Tomasz Golan and Zuzanna Drulis-Kawa},
  year={2021},
  eprint={2108.01234},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```

## License

Licensed under the [MIT License](LICENSE).
