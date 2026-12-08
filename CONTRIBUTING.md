# Contributing to Bacterial Colony Counter

Thank you for contributing to Bacterial Colony Counter! This guide covers local development setup, repository boundaries, quality rules, and the exact verification commands expected before opening a pull request.

## Local Development Setup

### Prerequisites

- Python 3.10+ (3.11 or 3.12 recommended)
- Node.js 20+ and npm (for `web/frontend`)
- [`uv`](https://docs.astral.sh/uv/) (optional, recommended for fast virtualenv management)

### 1. Python Environment (`core`, CLI, Backend API, Evals)

```bash
git clone https://github.com/RohanRajesh55/Bacterial-Colony-Counter.git
cd Bacterial-Colony-Counter

uv venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -e ".[backend,dev,mcp]"
```

Optional extras for model training or Raspberry Pi edge runtime:

```bash
# PyTorch + YOLOv8 training & evaluation
uv pip install -e ".[ml]"

# ONNX Runtime + Raspberry Pi thermal benchmarking
uv pip install -e ".[edge]"
```

Copy `.env.example` when running the API locally:

```bash
cp .env.example web/backend/.env
```

### 2. Web Frontend (`web/frontend`)

```bash
cd web/frontend
npm ci
npm run dev
```

## Architecture & Module Boundaries

| Path | Responsibility | Notes |
| --- | --- | --- |
| `core/` | Pure CV pipeline (`PreprocessingPipeline`, `PetriDishDetector`, `ClassicalColonyCounter`), `colony-counter` CLI, and MCP server | Must stay lightweight, deterministic, and independent of FastAPI/React or heavy training frameworks. |
| `web/backend/` | FastAPI REST service (inference, SQLite history, PDF reports, feedback queue, admin auth) | Must remain self-contained for Docker builds while keeping schema/behavior parity with `core/` and `cfu-counter-backend/`. |
| `cfu-counter-backend/` | Hugging Face Spaces / Mobile backend variant (`PORT=7860`, `YOLO_IMG_SIZE=640`) | Keep routes, schemas, security checks, and detector logic in sync with `web/backend/`. |
| `web/frontend/` | React 18 + Vite PWA dashboard | Centralize API URL resolution in `src/services/api.js`; never hardcode secrets or `localhost` inside components. |
| `mobile/` | Expo React Native mobile client | Configure backend origin via `EXPO_PUBLIC_API_URL`. |
| `cnn/`, `yolo/`, `scripts/` | PyTorch CNN & YOLOv8 training, ONNX/TFLite export, pruning, and Raspberry Pi benchmarking | Accept CLI arguments / env vars; never commit hardcoded local drive paths or model weights (`.pt`, `.pth`, `.onnx`). |
| `evals/` | Deterministic offline benchmark harness (`golden_cases.py`, `run_evals.py`) | Zero live network or external DB dependencies allowed. |

### Safety & Quality Rules

- **Never commit secrets, datasets, model binaries, or SQLite `.db` files.**
- **Validate untrusted inputs at boundaries:** enforce size/dimension limits and magic-byte image decoding on uploads, sanitize filenames before `Content-Disposition`, and strictly resolve path IDs against base directories.
- **No silent precision or parity drift:** if you update the 7 AGAR class names, `PetriDishDetector`, or `PredictionResponse` schema, update both backend copies, `core/`, `yolo/data.yaml`, and frontend constants, then run the parity tests.
- **Offline CI determinism:** all unit tests, integration tests, and evals must run 100% offline with zero network calls or required `.pt`/`.pth` weights.

## Pre-PR Verification Commands

Run every check below from the repository root before opening a pull request:

```bash
# 1. Python lint & static type checking
ruff check core tests evals web/backend cfu-counter-backend
mypy core

# 2. Offline test suites (core, backend API, cross-component parity, evals)
pytest -v
(cd web/backend && pytest -v)
(cd cfu-counter-backend && pytest -v)

# 3. Reproducible eval scorecard gate
python evals/run_evals.py --strict

# 4. Frontend lint, unit tests, and production bundle
(cd web/frontend && npm ci && npm run lint && npm test && npm run build)

# 5. Skill bundle validation & package build check
python scripts/validate_skill.py
python -m build
```

## Pull Request Expectations

- **Keep PRs focused and small:** one logical fix or feature per PR.
- **Update tests & docs:** add regression tests for bug fixes, update `evals/` if counting/detection accuracy changes, and update `docs/INTEGRATION.md` if CLI flags, env vars, or API endpoints change.
- **Complete the PR template checklist** matching the CI workflow checks.
