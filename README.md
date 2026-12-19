# Crop Protection System — Backend

A Python/FastAPI computer-vision service for detecting animals near agricultural fields, combining COCO-trained YOLO26 with open-vocabulary YOLO-World, farmer-reported crop damage and temporal alert rules. Built as a research/demo system, not a validated safety or production monitoring system.

**Companion repository:** [Crop Protection Frontend](https://github.com/Inam2806/Crop-Protection-Frontend)

## Contents

- [Features and architecture](#features-and-architecture)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [API reference](#api-reference)
- [Research evaluation](#research-evaluation)
- [Tests and troubleshooting](#tests-and-troubleshooting)
- [Repository hygiene and security](#repository-hygiene-and-security)

## Features and architecture

- Image upload and sampled camera-frame inference via a REST API.
- COCO YOLO26n and YOLO-World v2 detections; species-aware merging and person blocking.
- YOLO-World prompts for boar, monkey, deer, nilgai, buffalo, goat, peacock, leopard and tiger.
- Crop selection, farmer registration, reported damage records and CSV export. The harm/priority scores are provisional heuristics, not calibrated probabilities of crop loss.
- Temporal tracking and optional WhatsApp Cloud API notifications with per-camera cooldown.
- Offline comparison of COCO, World and fusion, with saved metric summaries for the UI.

```mermaid
flowchart LR
    A[React browser] --> B[Node development proxy /api]
    B --> C[FastAPI]
    C --> D[YOLO26 COCO]
    C --> E[YOLO-World]
    D --> F[Species-aware fusion]
    E --> F
    F --> G[Crop risk and temporal tracking]
    H[(Local farmer reports)] --> G
    G --> I[JSON detection result]
    G --> J[Optional WhatsApp notifications]
    I --> A
```

## Quick start

### 1. Prerequisites

- Python 3.11 or 3.12 recommended (not a pinned/tested interpreter matrix), pip and Git.
- Several GB of free disk space for PyTorch, model weights and the virtual environment. CPU inference is possible but may be slow; compatible acceleration depends on PyTorch and hardware.
- Internet access for packages and first-time model/CLIP downloads. No WhatsApp account or research dataset is required for basic detection.

### 2. Get the source

Clone the backend repository using its GitHub **Code → HTTPS** URL, or extract the backend archive, then open the directory containing `server.py` and `requirements.txt`.

The backend repository URL was not available when this documentation was prepared. If publishing it as `Crop-Protection-Backend`, add its real URL to both READMEs once it exists.

### 3. Create an isolated environment

macOS / Linux:

```bash
python3 --version
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Windows PowerShell:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks activation, use `venv\Scripts\python.exe` directly for pip and server commands. Install dependencies from `requirements.txt`, not by copying another machine's environment. For exact future reproduction, record the working interpreter and `python -m pip freeze` in a separately reviewed lock file.

### 4. Obtain model weights

| Model | Default filename | Role |
| --- | --- | --- |
| YOLO26n | `yolo26n.pt` | COCO animal and person detections |
| YOLO-World v2 small | `yolov8s-worldv2.pt` | Additional wildlife classes |

Place both trusted weight files beside `server.py`. They were present in the original backend archive (about 5.5 MB and 25.9 MB respectively). They are excluded from Git by default. To obtain official pretrained files, use the installed Ultralytics package from the backend directory:

```bash
python -c "from ultralytics import YOLO, YOLOWorld; YOLO('yolo26n.pt'); YOLOWorld('yolov8s-worldv2.pt')"
```

Ultralytics normally downloads recognized missing official weights. The first startup may also download/install CLIP-related assets when `set_classes()` runs. If automatic downloads fail, obtain the correct weights from the official [YOLO26](https://docs.ultralytics.com/models/yolo26/) and [YOLO-World](https://docs.ultralytics.com/models/yolo-world/) sources. Use only trusted checkpoints; arbitrary PyTorch files can be unsafe. The backend supports alternative file paths via `MODEL_NAME` and `WORLD_MODEL_NAME`. Do not substitute custom checkpoints without verifying class labels and evaluation.

For exact reproduction of the original archive, its SHA-256 values were:

```text
9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef  yolo26n.pt
9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792  yolov8s-worldv2.pt
```

A different upstream release may have a different hash. Review model/dependency licensing before redistribution; see [Ultralytics licensing](https://www.ultralytics.com/license).

### 5. Run the backend

```bash
python server.py
```

Or explicitly bind to localhost:

```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs> (Swagger) and <http://127.0.0.1:8000/health>.

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model-info
```

`status: ok` means the expected detectors are healthy; with both enabled, `active_models` should include `coco` and `world`. `degraded` means one or more expected detectors failed or are missing even if HTTP returns 200. Inspect terminal logs and `detector_status`.

In Swagger, open `POST /detect`, click **Try it out**, upload a JPG or PNG and execute. Or, with alerts disabled and no API key set:

```bash
curl -X POST http://127.0.0.1:8000/detect \
  -F 'file=@/path/to/animal.jpg' \
  -F 'source=upload' -F 'camera_id=CAM-01'
```

### 6. Run the frontend in a second terminal

```bash
git clone https://github.com/Inam2806/Crop-Protection-Frontend.git
cd Crop-Protection-Frontend
npm ci
npm start
```

Open <http://localhost:3000>. Read the frontend README for proxy configuration and the explicit `http-proxy-middleware@2` dependency repair if needed. Keep the backend running. No database setup is needed for the current local JSON-based demo.

For subsequent backend runs, activate `venv` and run `python server.py` from the backend root.

## Configuration

Copy `.env.example` to `.env`. The project loads `.env` from the backend directory through `config.py`. Restart the server after changing values.

| Variable | Local default / purpose |
| --- | --- |
| `HOST`, `PORT` | Example sets `127.0.0.1`, `8000`; source otherwise binds to `0.0.0.0` |
| `MODEL_NAME`, `WORLD_MODEL_NAME` | Default weight filenames above |
| `ENABLE_WORLD_DETECTOR` | `true`; set `false` temporarily for COCO-only debugging |
| `DETECTION_CONF`, `MERGE_IOU` | `0.30`, `0.50` |
| `MAX_UPLOAD_MB`, `MAX_IMAGE_PIXELS` | 10 MB, 16 million pixels |
| `CORS_ORIGINS` | Comma-separated permitted browser origins |
| `SAVE_SNAPSHOTS` | `false`; enable only with appropriate data permissions |
| `META_ALERTS_ENABLED` | `false` |
| `ALERT_API_KEY` | Empty for local demo; protect applicable routes when configured |
| `FARMER_DATA_FILE`, `FARMER_CSV_EXPORT_FILE` | Optional custom paths; defaults under `data/` |

### Optional WhatsApp notifications

Use Meta Cloud API credentials from your own authorized WhatsApp Business setup. Set `META_ACCESS_TOKEN`, `META_PHONE_NUMBER_ID`, `META_TO` (comma-separated authorized recipients), and a strong `ALERT_API_KEY`. Set `META_MESSAGE_MODE` to `session` or configure the applicable approved template with `META_TEMPLATE_NAME` and `META_TEMPLATE_LANGUAGE`. Verify Meta's current API version and messaging requirements. Only enable `META_ALERTS_ENABLED=true` after configuration. Put the same key in frontend `.env` as `BACKEND_API_KEY` (Node proxy only). Protected requests use `X-API-Key`; when alerts are enabled without a key, those routes reject requests. Check `/alert-config` and `/alert-status`.

Camera alerts use temporal evidence, confidence thresholds and cooldown. Default dwell setting is 10 seconds; upload alerts are off unless enabled with `META_ALERT_ON_UPLOAD`. Meta accepting a request does not prove delivery. Never publish access tokens, recipient numbers or real farm locations. Keep alerts disabled for ordinary setup.

## API reference

Base URL: `http://127.0.0.1:8000`. The React development proxy rewrites `/api/...` to `/...` on this server.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/`, `/health` | Model status and API health |
| GET | `/model-info` | Loaded models and labels |
| POST | `/detect` | Multipart image; optional camera/session, location and farmer fields |
| GET, POST | `/farm-location` | Read/save location |
| GET, POST | `/farm-crop` | Read/select crop |
| GET, POST | `/farmers` | List/register farmers |
| GET, POST | `/farmer-reports` | List/create damage reports |
| DELETE | `/farmer-reports/{report_id}` | Remove a report |
| GET | `/farmer-reports.csv` | Export reports |
| GET | `/harm-matrix` | Crop harm data |
| GET | `/risk-methodology` | Risk methodology |
| GET | `/alert-config`, `/alert-status` | Alert configuration/status |
| GET | `/evaluation-results` | Saved offline evaluation summary |
| GET | `/static/detections/...` | Saved snapshots, if available |

See `/docs` for exact request parameters and response schemas. Routes with the API-key dependency require the configured header. Static files are not protected by that dependency; don't expose sensitive snapshots.

## Project structure

```text
backend/
├── server.py                 # FastAPI routes and startup
├── config.py                 # Environment settings and labels
├── detectors.py              # COCO/World orchestration
├── world_detector.py         # Wildlife prompts and inference
├── merging.py                # Detection fusion
├── models.py                 # Detection data structures
├── harm_matrix.py            # Farmer-reported crop harm rules
├── temporal_tracking.py      # Tracking and dwell rules
├── farmer_store.py           # Local JSON/CSV persistence
├── meta_alerts.py            # WhatsApp integration
├── evaluation_dashboard.py   # Saved metrics for frontend
├── utils.py                  # JSON and snapshots
├── send_meta_test.py         # Optional Meta test utility
├── validate_harm_scores.py   # Harm-score validation helper
├── requirements.txt
├── requirements-test.txt
├── evaluation/               # Evaluation scripts and mapping
├── tests/                    # Backend tests
├── data/                     # Local generated records; README may be tracked
├── static/detections/        # Generated at startup; snapshots excluded
├── results/                  # Optional research output
├── .env.example
├── .gitignore
└── README.md
```

`dataset/`, `weights/`, model binaries, virtual environments, private records, captured images and most generated results are deliberately not committed. The server creates snapshot directories at startup; farmer records are initialized on use.

## Research evaluation

Basic inference does not require the dataset. For benchmark reproduction, obtain the original Animal Intrusion dataset from its authorized source, preserve its original test split and place it under `dataset/test/images` and `dataset/test/labels`. The original data download URL/version was not supplied; maintainers should document it and its license before publishing benchmark claims. Review IDs, bounding-box format and mapping against the actual dataset.

```bash
mkdir -p results
python evaluation/prepare_yolo_dataset.py inspect --dataset dataset --split test
python evaluation/prepare_yolo_dataset.py review --dataset dataset --output-dir results/class_review --per-class 3
python evaluation/prepare_yolo_dataset.py convert --dataset dataset --split test --class-map evaluation/class-map-animal-intrusion.json --output results/test_coco.json
python evaluation/run_detection.py --annotations results/test_coco.json --images dataset/test/images --output results/predictions.json
python evaluation/score_detection.py --annotations results/test_coco.json --predictions results/predictions.json --output results/detection_metrics.json
python evaluation/score_union_ablation.py --annotations results/test_coco.json --predictions results/predictions.json --output results/union_diagnostic.json
```

Read `evaluation/README.md` for methodology, but note that the supplied archive does not contain `sample_video.py` or `score_field.py` referenced by older evaluation docs/tests. Do not claim that those workflows run until missing files are restored. The results dashboard works with reviewed `detection_metrics.json` and optional matching `union_diagnostic.json`; without results it reports unavailable rather than requiring them for inference. The exploratory union was proposed after viewing the test set; validate on fresh held-out data. No real farm-trial effectiveness is established.

## Tests and troubleshooting

```bash
python -m pip install -r requirements-test.txt
python -m pytest tests -q
python -m pytest evaluation/tests/test_yolo_prepare.py -q
```

`evaluation/tests/test_metrics.py` imports missing `score_field.py` in the supplied archive; restore it before running that test or the whole evaluation suite. The commands above are documented from source inspection, not a guarantee of passing tests.

| Issue | Resolution |
| --- | --- |
| `ModuleNotFoundError` | Activate the correct venv; install requirements with `python -m pip`. |
| Model not loaded / degraded | Check logs, correct weight paths, package compatibility, download access and CLIP dependencies. |
| `Address already in use` | On macOS/Linux run `lsof -iTCP:8000 -sTCP:LISTEN`; stop your old server or choose another port and update frontend `BACKEND_URL`. |
| CORS / `/api` errors | Use the frontend proxy, check `BACKEND_URL`, restart frontend, allow correct origins if directly calling backend. |
| HTTP 401 / 503 with alerts | Match the proxy key to `ALERT_API_KEY`; ensure enabled alerts have required settings. |
| HTTP 400 / 413 / 422 | Check image MIME, size, fields and validation detail in Swagger. |
| Slow inference | Use smaller frames, Eco scan mode, CPU/GPU compatible PyTorch; test COCO-only mode temporarily. |
| No evaluation results | Optional metrics were not provided; run evaluation or restore reviewed JSON summaries. |

## Repository hygiene and security

- Commit source, dependency manifests, sample configuration, tests and reviewed documentation/metrics. Keep datasets, real data, model binaries, secrets and local environments out of Git. Audit even the whitelisted metrics before publishing.
- The supplied `data/README.md` says the distributed project contains no farmer data, but the supplied archive actually includes local JSON and CSV. Do not commit these. Review old docs and history for private paths/identifiers.
- `.gitignore` only affects untracked files. If an ignored file was already staged/tracked, use `git rm --cached -- path/to/file` (or `git rm -r --cached -- path/to/folder`) to untrack it without deleting the local copy. Rotate exposed secrets; removing them in a new commit does not erase old history.
- For a public backend, implement real authentication/authorization, HTTPS, rate limiting, secure persistence, and data retention controls. The local proxy is not user authentication. Use a trusted environment for testing only; do not treat alerts as a substitute for established wildlife safety practices.
- No project license was provided. Maintainers should decide and document licensing for their code, models and dataset; public availability does not itself grant reuse rights.

## Contributing

Open an issue with the OS, Python version, dependency versions, model status and sanitized logs. Do not attach private farm images or credentials. Keep changes focused and document new environment variables and setup steps.
