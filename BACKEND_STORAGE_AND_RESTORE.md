# Crop Protection Backend — Storage Cleanup and Recovery

This guide is for the existing `backend/` directory on macOS. Keep the code and small model files locally; there is no need to clone the repository again. Run commands from the directory containing `server.py` and `requirements.txt`. No command in this guide needs to delete source files.

## 1. What to keep and what to remove

| Item | Approximate size in original screenshot | Action |
|---|---:|---|
| `dataset/` | 2.61 GB | Only needed for fresh research evaluation. Keep a verified external backup before removing. |
| `venv/` | 921.8 MB | Recreate when needed; remove if unused. |
| `yolo_env/` | 868.7 MB | Keep if it is your working environment; otherwise recreate one environment later. |
| `weights/` | 354 MB | Unknown contents. Keep or back up separately before removing. |
| `__pycache__/` | 171 KB | Recreated automatically. |
| `yolo26n.pt` | 5.5 MB | Keep. |
| `yolov8s-worldv2.pt` | 25.9 MB | Keep. |
| All `.py` files, `requirements*.txt`, `.md` files, `.gitignore`, evaluation and tests | Small | Keep. |
| `results/`, `data/`, `static/`, farm/class JSON files, `.env`, `.env.example` | Small | Keep locally, including historical results and private configuration. Never publish private data or secrets. |
| `Archive.zip` | 33.1 MB | Keep as backup unless another verified copy exists. It is not a backup of the large dataset or custom weights. |

Recommended if you still use the app: keep your working `yolo_env/`, remove unused `venv/` and backed-up `dataset/` (about 3.53 GB). If archiving the app, remove both environments (about 4.40 GB including dataset). Removing backed-up, unused `weights/` as well would save about 4.75 GB. Actual sizes may differ. Do not restore both environments unless a separate workflow requires it.

## 2. Before cleanup

Stop the running FastAPI server with Ctrl+C. In your backend directory:

```bash
pwd
ls -la
du -sh dataset venv yolo_env weights 2>/dev/null
find weights -type f -print
```

The archived source uses root-level `yolo26n.pt` and `yolov8s-worldv2.pt` by default (`config.py`). Your private `.env` or shell environment may override `MODEL_NAME` or `WORLD_MODEL_NAME`, so check those settings locally before removing `weights/`. Do not paste your secrets into GitHub.

Record the working Python version and installed packages before removing the environment (while that environment is active):

```bash
python --version
python -m pip freeze > local-requirements-freeze.txt
```

Keep this snapshot locally; inspect for private paths or nonportable packages before sharing. Back up the dataset and any custom weights to an external drive or other suitable storage and verify that the copy opens and contains the expected files. Preserve dataset YAML metadata, class mapping and split files in the backup. The original dataset revision is unknown.

## 3. Remove large folders safely

In Finder, use Command+Shift+. to display hidden files if needed. Move only the unwanted folders to Trash. Keep the active environment if you will use it immediately; otherwise deactivate it first (`deactivate`). Alternatively, after verifying backups, run these commands **one at a time**, as applicable:

```bash
# Move the unused environment (if present) to a unique Trash path
mv venv "$HOME/.Trash/CropProtection-venv-$(date +%Y%m%d-%H%M%S)"
# Only after verifying the external dataset backup
mv dataset "$HOME/.Trash/CropProtection-dataset-$(date +%Y%m%d-%H%M%S)"
# Optional: only if you are archiving the project and this env is no longer active
mv yolo_env "$HOME/.Trash/CropProtection-yolo_env-$(date +%Y%m%d-%H%M%S)"
```

For `weights/`, do not remove until you identify its contents, confirm no active model refers to it, and verify a separate backup. Moving to Trash does not free disk space until Trash is emptied. Test the backend before emptying Trash. Avoid using `rm -rf` on the project.

## 4. Run the backend again

If you kept `yolo_env/` and it works:

```bash
source yolo_env/bin/activate
python -m pip check
python server.py
```

If both environments were deleted, create **one** new environment. Python 3.11 or 3.12 is recommended. Use the original Python version if known. Substitute `python3` below only if it points to an appropriate version.

```bash
python3 --version
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python server.py
```

The original requirements install FastAPI, Uvicorn, Ultralytics, OpenCV, NumPy, requests and related dependencies; PyTorch is installed through dependencies. These requirements use version ranges, so this is not guaranteed to recreate identical library versions. Your local freeze file can help with exact reproduction, subject to compatibility. First startup may need internet access for additional model dependencies. Keep original model files rather than redownloading.

In a second terminal, check:

```bash
curl http://127.0.0.1:8000/health
```

Confirm status `ok` rather than `degraded` and test an image in http://127.0.0.1:8000/docs. If `.env` sets a different port, use that port. If a protected endpoint returns 401, check the backend API key and frontend proxy configuration privately. The server's default bind is 0.0.0.0; for local-only use you can run `python -m uvicorn server:app --host 127.0.0.1 --port 8000`.

## 5. Restore the dataset only for research evaluation

The public source lists `dataset.zip` (2.6 GB):

- Dataset: https://huggingface.co/datasets/pt-sk/Animal_Intrusion
- Files: https://huggingface.co/datasets/pt-sk/Animal_Intrusion/tree/main
- Download: https://huggingface.co/datasets/pt-sk/Animal_Intrusion/resolve/main/dataset.zip

The file listing was checked on December 20, 2026. The full download has not been tested and the original revision is unknown. Prefer restoring your verified original backup for exact research reproduction. Do not download the entire 22.3 GB repository: only `dataset.zip` is needed.

If you have the previously supplied `restore_backend.py` and `restore_manifest.json`, use the existing restoration helper from the backend root:

```bash
# Download just the original-named dataset plus reinstall/check environment
python3 restore_backend.py --full
# OR use a verified original dataset ZIP rather than downloading
python3 restore_backend.py --dataset-zip /absolute/path/to/dataset.zip
```

The helper validates the original 750 test filenames and matching labels, not the actual image/label contents. It may reinstall an environment even if another environment exists. Leave sufficient disk space for both the archive and extracted data plus libraries (8–12 GB or more). If you only want the dataset and already have a working environment, use the direct download instead:

```bash
python -m pip install huggingface_hub
hf download pt-sk/Animal_Intrusion dataset.zip --repo-type dataset --local-dir downloads
unzip -l downloads/dataset.zip | head -40
```

Extract into a separate staging folder (only if the dataset ZIP is trusted):

```bash
mkdir -p dataset_staging
unzip downloads/dataset.zip -d dataset_staging
find dataset_staging -type d -name test
```

Inspect the layout. Move the actual dataset root (the directory containing `train`, `val`, and `test`) to `backend/dataset/` using Finder; do not create a nested `dataset/dataset/`. Do not overwrite an existing dataset. The original layout also contained `remaining samples`; keep it for a complete backup. Expected evaluation paths are `dataset/test/images` and `dataset/test/labels`.

Validate before evaluating:

```bash
python evaluation/prepare_yolo_dataset.py inspect --dataset dataset --split test
# If you retained the restore helper and manifest:
python3 restore_backend.py --verify-dataset
```

The original split had 750 images and 750 label files. Matching filenames alone does not prove content identity. Keep `results/test_coco.json` and other existing research artifacts. To avoid overwriting previous predictions, use new filenames:

```bash
python evaluation/run_detection.py --annotations results/test_coco.json --images dataset/test/images --output results/restored_predictions.json
python evaluation/score_detection.py --annotations results/test_coco.json --predictions results/restored_predictions.json --output results/restored_metrics.json
```

After verification, you can remove the temporary downloaded archive and extraction folder if you already have a verified backup. Do not delete the only dataset backup or any files needed to reproduce your results.

## 6. GitHub

Keep `dataset/`, `venv/`, `yolo_env/`, `weights/`, `.env`, and private records/snapshots excluded from Git. Keep the two root-level model files locally even if ignored by Git. Add this guide to the repository if desired:

```bash
git add BACKEND_STORAGE_AND_RESTORE.md
git commit -m "Document backend storage cleanup and recovery"
git push origin master
```

If your README already exists, link to this guide with `[Storage cleanup and recovery](BACKEND_STORAGE_AND_RESTORE.md)`. Nothing in this workflow requires changing or overwriting your existing backend code.

## Verification limits

Based on the supplied source archive and screenshot, not a live inspection of your Mac. The local dataset and `weights/` contents were not supplied, so custom weight usage and the exact dataset version cannot be confirmed. The complete installation and inference were not executed. Test the working backend before permanently deleting files.
