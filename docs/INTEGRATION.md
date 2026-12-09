# Integration & Developer Reference

This document details package installation, CLI commands, REST API endpoints, environment configuration, MCP server integration, and contributor verification workflows.

## 1. Package Installation

| Install Target | Command | Included Capabilities |
| --- | --- | --- |
| Core CV + CLI | `pip install -e .` | `core` preprocessing, `PetriDishDetector`, `ClassicalColonyCounter`, `colony-counter` CLI |
| Web Backend API | `pip install -e ".[backend]"` | FastAPI, SQLAlchemy, Pydantic Settings, FPDF2 PDF reporting |
| ML Training & Eval | `pip install -e ".[ml]"` | PyTorch, torchvision, Ultralytics YOLOv8, Albumentations, scikit-learn, pandas |
| Edge Inference | `pip install -e ".[edge]"` | ONNX Runtime, `psutil` |
| MCP Server | `pip install -e ".[mcp]"` | `colony-counter-mcp` stdio MCP server |
| Contributor Dev Suite | `pip install -e ".[backend,dev,mcp]"` | Everything needed for tests, `ruff`, `mypy`, `build`, and offline evals |

## 2. CLI Reference (`colony-counter`)

Global flag: `--verbose` / `-v` enables debug logging.

| Command | Arguments & Flags | Output |
| --- | --- | --- |
| `colony-counter info` | — | JSON with package version and the 7 AGAR classes |
| `colony-counter detect-dish <image>` | `--padding 0.02`, `--output-mask <path>` | JSON with `detected`, `method`, `confidence`, `center`, `radius`, `axes`, `angle` |
| `colony-counter count <image>` | `--min-area 12`, `--max-area 12000`, `--min-circularity 0.35`, `--output-image <path>`, `--include-boxes` | JSON with `total_count`, `dish_detected`, `dish_confidence`, and count or box list |
| `colony-counter preprocess <input>` | `--output processed_output`, `--workers 4`, `--debug` | Normalizes a single image or directory into output images + `failures.txt` |
| `colony-counter validate-labels <txt>` | `--num-classes 7` | JSON validation report checking YOLO format, class bounds, and `[0, 1]` coordinates |

## 3. Python API Quick Reference

```python
import cv2
from core import PreprocessingPipeline, PetriDishDetector, ClassicalColonyCounter

image = cv2.imread("plate.jpg")

# 1. Detect petri dish
dish = PetriDishDetector(padding_ratio=0.02).detect(image)

# 2. Preprocess lighting & mask rim
prep = PreprocessingPipeline().process_image(image)

# 3. Deterministic offline colony counting
counts = ClassicalColonyCounter().count(image, draw_boxes=True)
print(counts["total_count"], counts["detections"])
```

## 4. FastAPI REST Endpoints

Both `web/backend` (default port `8000`) and `cfu-counter-backend` (default port `7860`) expose identical routes:

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/` | Public | Service metadata (`version`, `docs`) |
| `GET` | `/health` | Public | Model availability status (`cnn`, `yolo`, `classic`) |
| `POST` | `/api/predict` | Public (rate-limited) | Multipart upload (`image`, `model_type=yolo\|cnn\|classic`, `show_boxes`, `confidence_threshold`) |
| `GET` | `/api/history/` | Public | List persisted analyses ordered newest first |
| `DELETE` | `/api/history/{id}` | Public | Delete an analysis record by ID |
| `GET` | `/api/reports/{id}/pdf` | Public | Generate & stream a PDF report (`lab_name`, `researcher_name` query params) |
| `POST` | `/api/feedback` | Public | Submit corrected image + annotations for retraining review |
| `GET` | `/api/feedback/stats` | Public | Summary counts by feedback type and model |
| `GET` | `/api/feedback/image/{feedback_id}` | Public | Retrieve submitted feedback image (`image/jpeg`, `image/png`, `image/webp`) |
| `POST` | `/api/admin/login` | Public (rate-limited) | Exchange `ADMIN_PASSWORD` for bearer `X-Admin-Token` (returns `503` if unconfigured) |
| `POST` | `/api/admin/logout` | Token | Invalidate active `X-Admin-Token` |
| `GET` | `/api/admin/stats` | `X-Admin-Token` | Total analyses, total colonies, class distribution, pending feedback count |
| `GET` | `/api/admin/history` | `X-Admin-Token` | Lightweight history listing for admin table |
| `DELETE` | `/api/admin/history/{id}` | `X-Admin-Token` | Delete analysis entry |
| `GET` | `/api/feedback/list` | `X-Admin-Token` | List pending/approved feedback items |
| `POST` | `/api/feedback/{feedback_id}/annotate` | `X-Admin-Token` | Save YOLO bounding box draft (`labels.json`) |
| `POST` | `/api/feedback/{feedback_id}/approve` | `X-Admin-Token` | Approve entry and export YOLO `.txt`, metadata `.json`, and image to `RETRAINING_DIR` |
| `DELETE` | `/api/feedback/{feedback_id}` | `X-Admin-Token` | Reject and remove feedback directory |

### Example `POST /api/predict` (Offline Classic Mode)

```bash
curl -X POST "http://localhost:8000/api/predict" \
  -F "image=@plate.png" \
  -F "model_type=classic" \
  -F "show_boxes=true"
```

## 5. Environment Variables

See [.env.example](../.env.example) for the full template.

### Backend (`web/backend/.env` or `cfu-counter-backend/.env`)

| Variable | Default | Description |
| --- | --- | --- |
| `DEBUG` | `false` | FastAPI debug mode |
| `DEVICE` | `cpu` | PyTorch inference device (`cpu` or `cuda`) |
| `DATABASE_URL` | `sqlite:///./app.db` | SQLAlchemy connection string |
| `CORS_ORIGINS` | `["http://localhost:3000","http://localhost:5173"]` | Allowed CORS origins (JSON list) |
| `ADMIN_PASSWORD` | unset (`None`) | Required to enable `/api/admin/login` |
| `ADMIN_TOKEN_TTL_SECONDS` | `3600` | Admin session token lifetime |
| `RATE_LIMIT_RPM` | `60` | Max `/api/predict` calls per client IP per minute |
| `ADMIN_LOGIN_RATE_LIMIT_RPM` | `10` | Max `/api/admin/login` attempts per IP per minute |
| `CNN_MODEL_PATH` | `models/cnn/final_best.pth` | Path to trained CNN weights |
| `CNN_NUM_CONV_BLOCKS` | `8` | Must match `cnn_train.py` block depth |
| `CNN_CALIBRATION_FACTOR` | `1.0` | Linear calibration multiplier for CNN count predictions |
| `YOLO_MODEL_PATH` | `models/yolo/best.pt` | Path to trained YOLOv8 weights |
| `YOLO_CONF_THRESHOLD` | `0.40` | Default YOLO confidence threshold |
| `YOLO_IMG_SIZE` | `1024` (`640` on HF/Pi) | Inference image size |
| `MAX_IMAGE_SIZE_MB` | `10` | Upload size limit in MB |
| `FEEDBACK_DIR` | `feedback_data` | Pending feedback directory |
| `RETRAINING_DIR` | `data/retraining` | Approved YOLO retraining dataset export directory |

### Frontend (`web/frontend/.env`) & Mobile (`mobile/.env`)

| Variable | Default | Description |
| --- | --- | --- |
| `VITE_API_URL` | `http://localhost:8000/api` (dev) / `/api` (prod) | Backend API base URL |
| `VITE_ACCESS_CODE` | unset (disabled) | Optional UI passcode gate |
| `EXPO_PUBLIC_API_URL` | `http://localhost:8000` (web) / `http://10.0.2.2:8000` (native) | Backend URL for Expo mobile app |

## 6. MCP Server & Portable Agent Skill

Run the stdio MCP server after `pip install -e ".[mcp]"`:

```bash
colony-counter-mcp
```

Example MCP client config (`claude_desktop_config.json` / `.mcp.json`):

```json
{
  "mcpServers": {
    "bacterial-colony-counter": {
      "command": "colony-counter-mcp",
      "args": []
    }
  }
}
```

Metadata and portable skill artifacts:
- Registry manifest: [server.json](../server.json)
- Glama metadata: [glama.json](../glama.json)
- Skill bundle: [skills/colony-counter/SKILL.md](../skills/colony-counter/SKILL.md)
- Local validator: `python scripts/validate_skill.py`

## 7. Cloud Hosting (Cloudflare Workers + Render / Docker Hosts)

### Backend on Render (or Railway / Fly.io / Hugging Face Spaces)

The repository ships a [render.yaml](../render.yaml) Blueprint targeting `web/backend/` using [requirements-render.txt](../web/backend/requirements-render.txt), which runs FastAPI + OpenCV (`classic` mode) comfortably inside Render's 512 MB free tier:

1. Connect the GitHub repository in Render (**New -> Blueprint**) or create a Web Service with:
   - **Root Directory:** `web/backend`
   - **Build Command:** `pip install --no-cache-dir -r requirements-render.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/health`
2. Set `CORS_ORIGINS` (comma-separated or JSON array) to your deployed frontend origin (for example `https://bacterial-colony-counter.<subdomain>.workers.dev`), and set `ADMIN_PASSWORD` only if you want admin routes enabled.
3. To serve YOLOv8 (`best.pt`) or CNN (`final_best.pth`) weights in production, deploy via [web/backend/Dockerfile](../web/backend/Dockerfile) or [cfu-counter-backend/Dockerfile](../cfu-counter-backend/Dockerfile) (Hugging Face Spaces / Fly.io / Railway / Render Starter+ with persistent disk).

### Frontend on Cloudflare Workers Static Assets

The repository includes [web/frontend/cloudflare.config.ts](../web/frontend/cloudflare.config.ts) (`notFoundHandling: "single-page-application"`, observability logs/traces enabled), [deploy-cloudflare.yml](../.github/workflows/deploy-cloudflare.yml), and an optional Worker API proxy [web/frontend/worker.js](../web/frontend/worker.js):

1. Build the Vite SPA in `web/frontend/` with your live backend API URL:
   ```bash
   cd web/frontend
   npm ci
   VITE_API_URL="https://<your-backend-host>/api" npm run build
   npx --yes cf@^1.0.0 deploy ./dist
   ```
   (When using [deploy-cloudflare.yml](../.github/workflows/deploy-cloudflare.yml), set repository secrets `CLOUDFLARE_API_TOKEN` & `CLOUDFLARE_ACCOUNT_ID`, plus variables `CLOUDFLARE_DEPLOY=true` and `VITE_API_URL`.)
2. Alternatively, if deploying [web/frontend/worker.js](../web/frontend/worker.js) in front of the static assets, leave `VITE_API_URL` unset and set `BACKEND_URL` on the Worker so `/api/*` and `/health` stream same-origin without CORS overhead.
3. When no YOLO weights are loaded on the backend, `/analyzer` automatically switches from YOLO to `Classic CV` based on `/health`.

## 8. Contributor & Testing Commands

```bash
ruff check core tests evals web/backend cfu-counter-backend scripts/validate_skill.py
mypy core
pytest -v
(cd web/backend && pytest -v)
(cd cfu-counter-backend && pytest -v)
python evals/run_evals.py --strict
python scripts/validate_skill.py
(cd web/frontend && npm ci && npm run lint && npm test && npm run build)
```
