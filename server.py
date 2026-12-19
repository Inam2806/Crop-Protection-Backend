
import json
from collections import Counter
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile, Request, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from config import (
    ALLOWED_ORIGINS,
    API_VERSION,
    FARM_LOCATION_FILE,
    HUMAN_SAFETY_ANIMALS,
    SNAPSHOT_DIR,
    STATIC_DIR,
    _env_bool,
    settings,
)
from detectors import CocoDetector, DetectorEnsemble, WorldDetector, build_ensemble
from utils import read_json, save_snapshot, atomic_write_json
from meta_alerts import AlertSettings, MetaNotifier, compact_label, validate_camera_id
from temporal_tracking import TemporalHarmTracker, reported_alert_level
from harm_matrix import (
    ANIMALS, CROPS, coverage, list_crop_harm,
    load_farm_crop, rank_detections_by_risk, save_farm_crop,
)
from farmer_store import (create_farmer, list_farmers, get_farmer,
    update_farmer_crop, add_report, list_reports, export_csv, delete_report)
from evaluation_dashboard import load_evaluation_dashboard

log = logging.getLogger("crop-protection")

os.makedirs(SNAPSHOT_DIR, exist_ok=True)
notifier = MetaNotifier(AlertSettings.from_env())
tracker = TemporalHarmTracker.from_env()
latest_alerts = {}  # Latest completed send per camera; bounded by camera IDs in this process.


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ensemble = build_ensemble(settings)
    app.state.notifier = notifier
    app.state.tracker = tracker
    app.state.latest_alerts = latest_alerts
    yield


app = FastAPI(
    title="Crop Protection System API",
    description="Animal detection for protecting crops (COCO + Indian wildlife)",
    version=API_VERSION,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def get_ensemble() -> DetectorEnsemble:
    return app.state.ensemble


def require_api_key(x_api_key: Optional[str] = Header(None, alias='X-API-Key')):

    cfg = app.state.notifier.cfg
    if cfg.enabled and not cfg.api_key:
        raise HTTPException(status_code=503, detail='Set ALERT_API_KEY before enabling Meta alerts')
    if cfg.api_key and not secrets.compare_digest(x_api_key or '', cfg.api_key):
        raise HTTPException(status_code=401, detail='Missing or invalid X-API-Key')


def effective_location(latitude: Optional[float], longitude: Optional[float]) -> Optional[dict]:
    if (latitude is None) != (longitude is None):
        raise HTTPException(status_code=422, detail='Provide latitude and longitude together')
    if latitude is not None:
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise HTTPException(status_code=422, detail='Latitude/longitude out of range')
        return {'latitude': latitude, 'longitude': longitude, 'name': 'Camera-provided location'}
    try:
        return read_json(FARM_LOCATION_FILE)
    except (OSError, ValueError):
        log.warning('Saved farm location file is unreadable')
        return None


@app.get("/")
#konse model use kar rahe hai vo btayega
@app.get("/health")
async def health():
    ensemble = get_ensemble()
    expected = {"coco"} | ({"world"} if settings.world_enabled else set())
    model_status = ensemble.status
    missing = sorted(expected - set(ensemble.names))
    healthy = not missing and all(model_status.get(k, {}).get("healthy", False) for k in expected)
    return {
        "status": "ok" if healthy else "degraded",
        "version": API_VERSION,
        "active_models": ensemble.names,
        "missing_models": missing,
        "disabled_models": ensemble.disabled,
        "detector_status": model_status,
        "timestamp": datetime.now().isoformat(),
        "alerts": app.state.notifier.cfg.safe_status(),
    }

# class btayega number kya hai konse model se hai 
@app.get("/model-info")
async def model_info():
    ensemble = get_ensemble()
    sources = [
        {
            "key": d.name,
            "type": "local-yolo",
            "model": settings.model_path if isinstance(d, CocoDetector) else settings.world_model_path,
            "healthy": d.consecutive_failures == 0 and not d.disabled_reason,
            "last_error": d.last_error,
        }
        for d in ensemble.detectors
    ]

    coco_map: Dict[int, str] = {}
    for d in ensemble.detectors:
        if isinstance(d, CocoDetector):
            coco_map = d.animal_ids
    animal_labels = set(coco_map.values())
    for d in ensemble.detectors:
        if isinstance(d, WorldDetector):
            animal_labels.update(d.engine.labels)
    animal_labels = sorted(animal_labels)

    return {
        "sources": sources,
        "coco_animals": coco_map,
        "num_animal_classes": len(animal_labels),
        "animal_labels": animal_labels,
        "world_prompts": next(
            (d.engine.prompts for d in ensemble.detectors if isinstance(d, WorldDetector)), []),
        "world_specific_min_conf": settings.world_specific_min_conf,
        "merge_iou": settings.merge_iou,
        "single_model_min_conf": settings.single_model_min_conf,
        "coco_lookalike_min_conf": settings.coco_lookalike_min_conf,
        "specialist_min_conf": settings.specialist_min_conf,
        "min_confidence": settings.detection_conf,
        "person_blocker_conf": settings.person_blocker_conf,
    }


@app.get("/evaluation-results", dependencies=[Depends(require_api_key)])
async def evaluation_results():
    """Summaries from local offline runs, never dataset images or private reports."""
    try:
        report = load_evaluation_dashboard()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("Saved evaluation results could not be read: %s", exc)
        raise HTTPException(status_code=503, detail="Saved evaluation metrics are unreadable; rerun scoring.") from exc
    return JSONResponse(content=report, headers={"Cache-Control": "no-store"})


@app.get("/farm-location", dependencies=[Depends(require_api_key)])
async def get_farm_location():
    try:
        location = read_json(FARM_LOCATION_FILE)
    except Exception as exc:
        log.exception("Reading farm location failed")
        return JSONResponse(status_code=500, content={"success": False, "error": str(exc)})
    if location is None:
        return {"success": False, "message": "No farm location saved"}
    return {"success": True, "location": location}


@app.post("/farm-location", dependencies=[Depends(require_api_key)])
async def save_farm_location(request: Request):
    try:
        if "application/json" in request.headers.get("content-type", ""):
            data = await request.json()
        else:
            data = await request.form()
        latitude, longitude = float(data["latitude"]), float(data["longitude"])
        locationName = data.get("locationName")
    except (KeyError, ValueError, TypeError, AttributeError):
        raise HTTPException(status_code=422, detail="Valid latitude and longitude required")
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise HTTPException(status_code=422, detail="Latitude/longitude out of range")
    location = {
        "latitude": latitude,
        "longitude": longitude,
        "name": locationName or f"{latitude}, {longitude}",
        "timestamp": datetime.now().isoformat(),
    }
    try:
        atomic_write_json(FARM_LOCATION_FILE, location)
    except Exception as exc:
        log.exception("Saving farm location failed")
        return JSONResponse(status_code=500, content={"success": False, "error": str(exc)})
    log.info("Farm location saved: %s", location["name"])
    return {"success": True, "message": "Location saved", "location": location}


@app.get("/farm-crop", dependencies=[Depends(require_api_key)])
async def get_farm_crop(farmer_id: Optional[str] = None):
    try:
        selected = get_farmer(farmer_id)['crop'] if farmer_id else load_farm_crop()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"success": True, "crop": selected, "available_crops": CROPS,
            "score_status": "farmer_report_unverified"}


@app.post("/farm-crop", dependencies=[Depends(require_api_key)])
async def set_farm_crop(crop: str = Form(...), farmer_id: Optional[str] = Form(None)):
    try:
        data = update_farmer_crop(farmer_id, crop) if farmer_id else save_farm_crop(crop)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"success": True, "crop": data['crop'], "farmer_id": farmer_id}


# Farmer data is stored in a private local JSON file, never in /static.
# This is a demo without user identity verification. Configure the backend API key
# and real authentication before deployment to multiple untrusted users.
@app.get('/farmers', dependencies=[Depends(require_api_key)])
async def farmers_list():
    return {'success': True, 'farmers': list_farmers(),
            'note': 'Local demo profiles; farmer names are not authenticated identities'}


@app.post('/farmers', dependencies=[Depends(require_api_key)])
async def farmers_create(name: str = Form(...), crop: str = Form(...)):
    try:
        farmer = create_farmer(name, crop)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {'success': True, 'farmer': farmer}


@app.get('/farmer-reports', dependencies=[Depends(require_api_key)])
async def reports_list(farmer_id: Optional[str] = None):
    try:
        reports = list_reports(farmer_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {'success': True, 'reports': reports, 'total': len(reports)}


@app.post('/farmer-reports', dependencies=[Depends(require_api_key)])
async def reports_create(farmer_id: str = Form(...), animal: str = Form(...),
                         damage_level: str = Form(...), notes: str = Form('')):
    try:
        report = add_report(farmer_id, animal, damage_level, notes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {'success': True, 'report': report}


@app.delete('/farmer-reports/{report_id}', dependencies=[Depends(require_api_key)])
async def reports_delete(report_id: str, farmer_id: str):
    try:
        deleted = delete_report(farmer_id, report_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {'success': True, 'deleted': deleted}


@app.get('/farmer-reports.csv', dependencies=[Depends(require_api_key)])
async def reports_export_csv(farmer_id: Optional[str] = None):
    try:
        content = export_csv(farmer_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return Response(content=content, media_type='text/csv; charset=utf-8',
                    headers={'Content-Disposition': 'attachment; filename="farmer_reports.csv"'})


@app.get("/harm-matrix", dependencies=[Depends(require_api_key)])
async def harm_matrix_info(crop: Optional[str] = None, farmer_id: Optional[str] = None):
    if crop is not None and crop not in CROPS:
        raise HTTPException(status_code=422, detail=f"Unknown crop: {crop}")
    if farmer_id:
        try:
            farmer = get_farmer(farmer_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
    else:
        farmer = None
    selected = crop or (farmer['crop'] if farmer else load_farm_crop())
    return {
        'animals': ANIMALS, 'crops': CROPS, 'crop': selected,
        'farmer_id': farmer_id,
        'records': list_crop_harm(selected, farmer_id) if selected else [],
        'coverage': coverage(selected, farmer_id),
        'note': 'Only the selected farmer\'s latest animal/crop report controls alerts. Missing reports remain unknown.',
    }


@app.get("/risk-methodology")
async def risk_methodology():
    return {
        'formula': 'priority_score = YOLO_confidence * farmer_reported_damage_index',
        'meaning': 'Heuristic ordering index, not chance or objective severity of crop damage',
        'sources': ['selected farmer\'s latest submitted animal/crop damage level'],
        'alert_levels': ['medium', 'high'],
        'no_data': 'Missing remains unknown; no scores are fabricated',
        'scientific_validation': 'Requires independently verified attribution, yield measurements, controls, and held-out farm evaluation',
        'automatic_alerts_authorized': 'Existing opt-in detection notifications; not validated risk alarms',
    }


@app.get("/alert-config")
async def alert_config():
    """Safe configuration summary, without phone numbers or credentials."""
    result = app.state.notifier.cfg.safe_status()
    result["temporal_rule"] = {"alert_levels": ['medium', 'high'],
                               "observed_seconds_gt": tracker.dwell_seconds,
                               "max_tracking_gap_seconds": tracker.max_gap_seconds}
    result["human_safety"] = {"animals": sorted(HUMAN_SAFETY_ANIMALS),
                              "camera_only": True, "immediate": True,
                              "min_confidence": app.state.notifier.cfg.min_confidence}
    return result


@app.get("/alert-status", dependencies=[Depends(require_api_key)])
async def alert_status(camera_id: str = "CAM-01"):
    """Status of the last completed outbound send (not a delivery receipt)."""
    return {"camera_id": validate_camera_id(camera_id),
            "alert": app.state.latest_alerts.get(camera_id)}


async def _send_queued_alert(*, camera_id: str, session_id: str, track_ids: list[int],
                             camera_name: str, detections: list[dict], crop: Optional[str],
                             location: Optional[dict], request_id: str,
                             snapshot: Optional[str], human_safety: bool = False):
    """Run *after* /detect returns, so a slow Meta upload cannot freeze live boxes."""
    try:
        result = await app.state.notifier.maybe_send(
            camera_id=camera_id, camera_name=camera_name, source='camera',
            detections=detections, crop=crop, location=location,
            request_id=request_id, snapshot_factory=lambda: snapshot, reserved=True,
            cooldown_key=f'{camera_id}:human' if human_safety else camera_id,
        )
        app.state.latest_alerts[camera_id] = {**result, "request_id": request_id,
                                              "human_safety": human_safety}
        if not result.get('accepted_count'):
            # Retain the observation timer, but throttle resend attempts if
            # Meta denied the request (e.g. 24-hour session window expired).
            app.state.tracker.release_alert(camera_id, session_id, track_ids)
    except Exception:
        log.exception('Queued Meta alert failed for camera %s', camera_id)
        app.state.notifier._complete(f'{camera_id}:human' if human_safety else camera_id, False)
        app.state.tracker.release_alert(camera_id, session_id, track_ids)
        app.state.latest_alerts[camera_id] = {
            'provider': 'meta_whatsapp_cloud_api', 'status': 'failed',
            'camera_id': camera_id, 'accepted_count': 0, 'errors': ['Background send failed'],
            'message_statuses': [], 'request_id': request_id,
            'human_safety': human_safety,
        }


@app.post("/detect", dependencies=[Depends(require_api_key)])
async def detect(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
    camera_id: str = Form("CAM-01"),
    session_id: str = Form("default"),
    camera_name: str = Form("Field camera"),
    source: str = Form("upload"),
    farmer_id: Optional[str] = Form(None),
    human_in_field: bool = Form(False),
    debug: bool = False,
):
    request_id = uuid.uuid4().hex[:8]
    ensemble = get_ensemble()
    try:
        camera_id = validate_camera_id(camera_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if not session_id or len(session_id) > 64 or not all(c.isalnum() or c in "-_" for c in session_id):
        raise HTTPException(status_code=422, detail="session_id must be 1-64 alphanumeric/underscore/hyphen characters")
    camera_name = compact_label(camera_name) or camera_id
    if source not in {'camera', 'upload'}:
        raise HTTPException(status_code=422, detail='source must be camera or upload')
    location = effective_location(latitude, longitude)
    farmer = None
    if farmer_id:
        try:
            farmer = get_farmer(farmer_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    if not ensemble.names:
        raise HTTPException(status_code=503, detail="No active detection models available")

    payload = await file.read(settings.max_upload_bytes + 1)
    if len(payload) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Image too large")

    frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    height, width = frame.shape[:2]
    if height * width > int(os.getenv('MAX_IMAGE_PIXELS', '16000000')):
        raise HTTPException(status_code=413, detail='Image dimensions too large')

    try:
        started = time.perf_counter()
        result = await ensemble.detect(frame)
        detections, per_source = result.detections, result.per_source
        if result.all_failed:
            log.error("[%s] All detectors failed: %s", request_id, result.failed)
            return JSONResponse(status_code=503, content={
                "success": False, "request_id": request_id,
                "error": "All detection models failed on this request",
                "models_failed": result.failed, "detections": [], "count": 0,
            })
        elapsed_ms = (time.perf_counter() - started) * 1000
        log.info("[%s] %dx%d -> %d animal(s) in %.0f ms %s",
                 request_id, width, height, len(detections), elapsed_ms, per_source)

        crop = farmer['crop'] if farmer else load_farm_crop()
        annotated = rank_detections_by_risk([d.to_dict() for d in detections], crop, farmer_id)
        # Manual safety switch: no farmer damage report or crop is required.
        # Still-image uploads cannot activate it.
        for d in annotated:
            d['human_safety_qualified'] = (
                source == 'camera' and human_in_field
                and str(d.get('class', '')).lower() in HUMAN_SAFETY_ANIMALS
                and float(d.get('confidence', 0)) >= app.state.notifier.cfg.min_confidence)
        scored = [d for d in annotated if d["priority_score"] is not None]
        missing_models = sorted(({"coco"} | ({"world"} if settings.world_enabled else set())) - set(ensemble.names))
        snapshot = save_snapshot(frame, detections) \
            if settings.save_snapshots and detections else None
        # Match animals across successive sampled frames. Only camera frames
        # participate in the 10-second harm gate; a still image has no dwell time.
        temporal = None
        if source == 'camera':
            temporal = app.state.tracker.observe(
                camera_id, session_id, crop, annotated,
                app.state.notifier.cfg.min_confidence, farmer_id=farmer_id,
                human_in_field=human_in_field)
            due_ids = temporal['ready_track_ids']
            immediate = [d for d in annotated if d['human_safety_qualified']]
            # A human safety sighting takes priority: queue one message per
            # frame even when an older crop report also passed its dwell gate.
            mature = immediate or [d for d in annotated if d.get('track_id') in due_ids]
            cfg = app.state.notifier.cfg
            if not cfg.enabled:
                status = 'disabled'
            elif cfg.problems():
                status = 'not_configured'
            elif mature:
                status = app.state.notifier._reserve(
                    f'{camera_id}:human' if immediate else camera_id)
                if status == 'ok':
                    # Saving only when needed, rather than on every camera frame.
                    try:
                        snapshot = snapshot or save_snapshot(frame, detections)
                    except Exception:
                        log.exception('Failed to save alert snapshot; text fallback available')
                    if not immediate:
                        app.state.tracker.mark_alerted(camera_id, session_id, due_ids)
                    background_tasks.add_task(
                        _send_queued_alert, camera_id=camera_id, session_id=session_id,
                        track_ids=[] if immediate else due_ids, camera_name=camera_name, detections=mature,
                        crop=crop, location=location, request_id=request_id,
                        snapshot=snapshot, human_safety=bool(immediate))
                    status = 'queued'
            elif temporal['tracking']['qualifying_now']:
                status = 'observing'
            else:
                status = 'no_reported_alert_level' if annotated else 'no_animals'
            alert = {
                'provider': 'meta_whatsapp_cloud_api', 'enabled': cfg.enabled,
                'status': status, 'camera_id': camera_id,
                'qualifying_count': len(immediate) if immediate else temporal['tracking']['qualifying_now'],
                'accepted_count': 0, 'snapshot': snapshot if status == 'queued' else None,
                'image_url': None, 'message_statuses': [], 'errors': [],
                'request_id': request_id,
                'human_safety': bool(immediate),
            }
        else:
            # Preserve the original upload behavior (opt-in only); uploads
            # cannot satisfy a 10-second video persistence requirement.
            eligible = [d for d in annotated if reported_alert_level(d)]
            if not eligible:
                cfg = app.state.notifier.cfg
                status = ('disabled' if not cfg.enabled else
                          'upload_disabled' if not cfg.on_upload else
                          'no_reported_alert_level' if annotated else 'no_animals')
                alert = {'provider': 'meta_whatsapp_cloud_api', 'enabled': cfg.enabled,
                         'status': status, 'camera_id': camera_id, 'qualifying_count': 0,
                         'accepted_count': 0, 'snapshot': None, 'image_url': None,
                         'message_statuses': [], 'errors': [], 'request_id': request_id}
            else:
                alert = await app.state.notifier.maybe_send(
                    camera_id=camera_id, camera_name=camera_name, source=source,
                    detections=eligible, crop=crop, location=location,
                    request_id=request_id,
                    snapshot_factory=lambda: snapshot or save_snapshot(frame, detections),
                )
            snapshot = snapshot or alert.get('snapshot')

        response: Dict[str, Any] = {
            "success": True,
            "request_id": request_id,
            "detections": annotated,
            "risk_ranked_detections": scored,
            "farm_crop": crop,
            "farmer": ({'id': farmer['id'], 'name': farmer['name']} if farmer else None),
            "risk_coverage": {
                "scored": len(scored), "unscored": len(annotated) - len(scored)
            },
            "risk_method": "heuristic_confidence_times_farmer_report_index_not_probability",
            "risk_notice": "Crop alerts require the selected farmer's latest Medium/High animal/crop report. Human in field alerts use an explicit wildlife label list without farmer reports.",
            "human_in_field": source == 'camera' and human_in_field,
            "count": len(detections),
            "per_source_counts": per_source,
            "models_used": [n for n, c in per_source.items() if c >= 0],
            "models_disabled": ensemble.disabled,
            "models_unavailable": missing_models,
            "models_failed": result.failed,
            "partial": result.partial or bool(missing_models),
            "snapshot": snapshot,
            "camera": {"id": camera_id, "name": camera_name, "source": source},
            "animal_counts": dict(sorted(Counter(d['class'] for d in annotated).items())),
            "alert": alert,
            "tracking": temporal["tracking"] if temporal else None,
            "processing_ms": round(elapsed_ms),
            "timestamp": datetime.now().isoformat(),
            "image_info": {"filename": file.filename, "width": width, "height": height},
        }
        if debug:
            response["debug"] = {
                "raw_detections": [d.to_dict() for d in result.raw],
                "discarded": [x.to_dict() for x in result.discarded],
            }
        if location:
            response['location_used'] = location
        return response

    except Exception as exc:
        log.exception("[%s] Detection failed", request_id)
        return JSONResponse(status_code=500, content={
            "success": False, "request_id": request_id, "error": "Internal detection error; see server logs",
            "detections": [], "count": 0,
        })


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", 8000)),
        reload=_env_bool("UVICORN_RELOAD", False),
        log_level="info",
    )
