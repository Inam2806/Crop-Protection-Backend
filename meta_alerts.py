
from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import requests

from config import SNAPSHOT_DIR

log = logging.getLogger('crop-protection.meta-alerts')
PHONE_PATTERN = re.compile(r'^\+?[1-9]\d{7,14}$')
CAMERA_PATTERN = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$')
VERSION_PATTERN = re.compile(r'^v\d+\.\d+$')


def _flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {'true', '1', 'yes', 'on'}


def validate_camera_id(camera_id: str) -> str:
    camera_id = str(camera_id).strip()
    if not CAMERA_PATTERN.fullmatch(camera_id):
        raise ValueError('camera_id must be 1-48 letters, digits, underscores or hyphens')
    return camera_id


def compact_label(value: str, max_length: int = 70) -> str:
    return ''.join(c if c.isprintable() else ' ' for c in str(value)).strip()[:max_length]


@dataclass(frozen=True)
class AlertSettings:
    enabled: bool
    access_token: str
    phone_number_id: str
    recipients: tuple[str, ...]
    api_key: str
    mode: str
    graph_version: str
    template_name: str
    template_language: str
    template_image_header: bool
    cooldown_sec: float
    min_confidence: float
    on_upload: bool
    timeout_sec: float

    @classmethod
    def from_env(cls) -> 'AlertSettings':
        return cls(
            enabled=_flag('META_ALERTS_ENABLED'),
            access_token=os.getenv('META_ACCESS_TOKEN', '').strip(),
            phone_number_id=os.getenv('META_PHONE_NUMBER_ID', '').strip(),
            recipients=tuple(n.strip() for n in os.getenv('META_TO', '').split(',') if n.strip()),
            api_key=os.getenv('ALERT_API_KEY', '').strip(),
            mode=os.getenv('META_MESSAGE_MODE', 'session').strip().lower(),
            graph_version=os.getenv('META_GRAPH_VERSION', 'v23.0').strip(),
            template_name=os.getenv('META_TEMPLATE_NAME', '').strip(),
            template_language=os.getenv('META_TEMPLATE_LANGUAGE', 'en_US').strip(),
            template_image_header=_flag('META_TEMPLATE_IMAGE_HEADER'),
            cooldown_sec=max(0., float(os.getenv('META_COOLDOWN_SEC', '300'))),
            min_confidence=float(os.getenv('META_MIN_CONFIDENCE', '0.55')),
            on_upload=_flag('META_ALERT_ON_UPLOAD'),
            timeout_sec=max(1., float(os.getenv('META_TIMEOUT_SEC', '10'))),
        )

    def problems(self) -> list[str]: # upar ki value check karne ke liye
        if not self.enabled:
            return []
        issues = []
        if not self.access_token:
            issues.append('Set META_ACCESS_TOKEN (Meta Graph API access token)')
        if not self.phone_number_id.isdigit():
            issues.append('Set numeric META_PHONE_NUMBER_ID (not the displayed phone number)')
        if not self.recipients or any(not PHONE_PATTERN.fullmatch(n) for n in self.recipients):
            issues.append('Set META_TO to comma-separated verified/opted-in phone numbers')
        if not self.api_key or len(self.api_key) < 12:
            issues.append('Set ALERT_API_KEY to a random secret of at least 12 characters')
        if self.mode not in {'session', 'template'}:
            issues.append('META_MESSAGE_MODE must be session or template')
        if self.mode == 'template' and not self.template_name:
            issues.append('META_TEMPLATE_NAME is required in template mode')
        if not VERSION_PATTERN.fullmatch(self.graph_version):
            issues.append('META_GRAPH_VERSION must look like v23.0')
        if not 0 <= self.min_confidence <= 1:
            issues.append('META_MIN_CONFIDENCE must be in [0,1]')
        return issues

    def safe_status(self) -> dict: # ye function alert settings ka status return karta hai
        return {
            'provider': 'meta_whatsapp_cloud_api',
            'enabled': self.enabled,
            'api_key_required': self.enabled or bool(self.api_key),
            'ready': self.enabled and not self.problems(),
            'channel': 'whatsapp',
            'mode': self.mode,
            'recipients_count': len(self.recipients) if self.enabled else 0,
            'media_upload_ready': bool(self.enabled and self.access_token and self.phone_number_id),
            'template_configured': bool(self.template_name) if self.mode == 'template' else False,
            'min_confidence': self.min_confidence,
            'cooldown_sec': self.cooldown_sec,
            'on_upload': self.on_upload,
            'setup_issues': self.problems(),
            'note': 'Ready means locally configured, not that Meta accepted or delivered messages.',
        }


class MetaNotifier: # ye class MetaNotifier hai jo Meta WhatsApp Cloud API ke liye alert bhejne ka kaam karta hai
    def __init__(self, cfg: AlertSettings):
        self.cfg = cfg
        self._last_success: dict[str, float] = {}
        self._pending: set[str] = set()
        self._lock = threading.Lock()

    @property
    def _base(self) -> str:
        return f'https://graph.facebook.com/{self.cfg.graph_version}/{self.cfg.phone_number_id}'

    @property
    def _headers(self) -> dict:
        return {'Authorization': 'Bearer ' + self.cfg.access_token}

    def _reserve(self, camera_id: str) -> str:
        with self._lock:
            if camera_id in self._pending:
                return 'in_progress'
            if time.monotonic() - self._last_success.get(camera_id, -float('inf')) < self.cfg.cooldown_sec:
                return 'cooldown'
            self._pending.add(camera_id)
            return 'ok'

    def _complete(self, camera_id: str, accepted: bool) -> None:
        with self._lock:
            self._pending.discard(camera_id)
            if accepted:
                self._last_success[camera_id] = time.monotonic()

    @staticmethod
    def _response_json(response: requests.Response) -> dict:
        try:
            answer = response.json()
        except ValueError:
            answer = {}
        if not response.ok:
            error = answer.get('error') or {}
            message = compact_label(error.get('message') or 'Meta API rejected the request', 180)
            code = error.get('code', response.status_code)
            subcode = error.get('error_subcode')
            raise RuntimeError(f'Meta HTTP {response.status_code}, code {code}, subcode {subcode}: {message}')
        if not isinstance(answer, dict):
            raise RuntimeError('Unexpected Meta response format')
        return answer

    def _post_message(self, payload: dict) -> dict:
        try:
            response = requests.post(self._base + '/messages',
                                     headers={**self._headers, 'Content-Type': 'application/json'},
                                     json=payload, timeout=self.cfg.timeout_sec)
            result = self._response_json(response)
        except requests.RequestException as exc:
            raise RuntimeError(f'Meta connection failed: {type(exc).__name__}') from exc
        messages = result.get('messages') or []
        if not messages or not messages[0].get('id'):
            raise RuntimeError('Meta did not return a message ID')
        return {'type': payload['type'], 'id': messages[0]['id'],
                'status': 'accepted_by_meta_not_delivered'}

    def _upload_image(self, snapshot: str) -> str:
        # Snapshot URL is generated by save_snapshot(), never read arbitrary user path.
        if not isinstance(snapshot, str) or not re.fullmatch(r'/static/detections/[A-Za-z0-9_.-]+\.jpg', snapshot):
            raise RuntimeError('Unexpected snapshot path')
        path = Path(SNAPSHOT_DIR) / Path(snapshot).name
        if not path.is_file():
            raise RuntimeError('Snapshot JPEG is missing on disk')
        if path.stat().st_size > 5 * 1024 * 1024:
            raise RuntimeError('Snapshot is larger than the 5 MB image limit')
        try:
            with path.open('rb') as file_obj:
                response = requests.post(
                    self._base + '/media', headers=self._headers,
                    data={'messaging_product': 'whatsapp', 'type': 'image/jpeg'},
                    files={'file': (path.name, file_obj, 'image/jpeg')},
                    timeout=self.cfg.timeout_sec,
                )
            body = self._response_json(response)
        except requests.RequestException as exc:
            raise RuntimeError(f'Meta image upload failed: {type(exc).__name__}') from exc
        if not body.get('id'):
            raise RuntimeError('Meta media upload returned no ID')
        return str(body['id'])

    @staticmethod
    def _make_message(camera_id: str, camera_name: str, source: str, detections: list[dict],
                      crop: Optional[str], location: Optional[dict], request_id: str) -> tuple[str, str, Optional[tuple]]:
        counts = Counter(str(d['class']) for d in detections)
        summary = ', '.join(f'{count} {label}' for label, count in sorted(counts.items()))
        lat, lon = (location or {}).get('latitude'), (location or {}).get('longitude')
        coords = (float(lat), float(lon)) if lat is not None and lon is not None else None
        location_name = compact_label((location or {}).get('name', '') or 'Farm')
        map_url = f'https://www.google.com/maps?q={coords[0]:.6f},{coords[1]:.6f}' if coords else 'Not configured'
        description = (f'Location: {location_name} ({coords[0]:.6f}, {coords[1]:.6f})'
                       if coords else 'Location: Not configured')
        alert_levels = [d.get('harm_level') for d in detections
                        if d.get('harm_level') in ('medium', 'high')]
        highest_level = ('High' if 'high' in alert_levels else 'Medium'
                         if alert_levels else None)
        longest = max((float(d.get('visible_seconds', 0)) for d in detections), default=0.)
        duration = f'Observed for: {longest:.1f}s\n' if longest else ''
        harm_notice = (f'Highest farmer-reported damage level: {highest_level} (unverified)\n'
                       if highest_level else '')
        human_safety = any(d.get('human_safety_qualified') for d in detections)
        if human_safety:
            summary = f'HUMAN IN FIELD — WILDLIFE DETECTED: {summary}'
        safety_notice = ('HUMAN IN FIELD: wildlife detected. Move away safely.\n'
                         if human_safety else '')
        heading = ('⚠️ HUMAN IN FIELD — WILDLIFE DETECTED'
                   if human_safety else '🌾 CROP PROTECTION — ANIMAL DETECTED')
        message = (f'{heading}\n'
                   f'Camera: {camera_id} ({compact_label(camera_name) or camera_id})\n'
                   f'Animals in this frame: {len(detections)} ({summary})\n'
                   f'Crop: {crop or "Not selected"}\n'
                   f'{duration}{safety_notice}{harm_notice}'
                   f'{description}\nMap: {map_url}\n'
                   f'Time (UTC): {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}\n'
                   f'Event: {request_id}\n'
                   'Counts are per-frame detections, not distinct tracked animals. '
                   'Farmer reports are unverified, not validated crop-loss probabilities.')
        return message, summary, coords

    def _send_session(self, recipient: str, message: str, snapshot: Optional[str], coords: Optional[tuple],
                      camera_name: str = "Field camera") -> list[dict]:
        to = recipient.lstrip('+')
        base = {'messaging_product': 'whatsapp', 'recipient_type': 'individual', 'to': to}
        statuses = []
        image_sent = False
        if snapshot:
            try:
                media_id = self._upload_image(snapshot)
                statuses.append(self._post_message({**base, 'type': 'image',
                    'image': {'id': media_id, 'caption': message[:1024]}}))
                image_sent = True
            except Exception as exc:
                statuses.append({'type': 'image', 'status': 'failed',
                                 'error': 'Image alert failed: ' + str(exc)[:150]})
        if not image_sent:
            # If photo upload fails, preserve a useful text alert during an open
            # session. Do not silently drop the animal warning.
            statuses.append(self._post_message({**base, 'type': 'text',
                'text': {'preview_url': True, 'body': message}}))
        if coords:
            try:
                statuses.append(self._post_message({**base, 'type': 'location',
                    'location': {'latitude': coords[0], 'longitude': coords[1],
                                 'name': compact_label(camera_name) or 'Field camera',
                                 'address': f'GPS: {coords[0]:.6f}, {coords[1]:.6f}'}}))
            except Exception as exc:
                # The image/text may have been accepted even if pin submission fails.
                statuses.append({'type': 'location', 'status': 'failed', 'error': str(exc)[:200]})
        return statuses

    def _send_template(self, recipient: str, camera: str, summary: str, crop: str,
                       location: str, snapshot: Optional[str]) -> list[dict]:
        """Template must be APPROVED and contain exactly 4 body parameters:
        {{1}} camera; {{2}} animal summary; {{3}} crop; {{4}} location/map URL.
        Optionally, it must also have an IMAGE header if enabled in settings.
        Outside a 24h window, do not append free-form image or location messages.
        """
        components = [{'type': 'body', 'parameters': [
            {'type': 'text', 'text': s[:1024]} for s in (camera, summary, crop, location)]}]
        if self.cfg.template_image_header:
            if not snapshot:
                raise RuntimeError('Approved template needs image header but no snapshot is available')
            media_id = self._upload_image(snapshot)
            components.insert(0, {'type': 'header', 'parameters': [{'type': 'image', 'image': {'id': media_id}}]})
        payload = {'messaging_product': 'whatsapp', 'recipient_type': 'individual',
                   'to': recipient.lstrip('+'), 'type': 'template',
                   'template': {'name': self.cfg.template_name,
                                'language': {'code': self.cfg.template_language},
                                'components': components}}
        return [self._post_message(payload)]

    async def maybe_send(self, *, camera_id: str, camera_name: str, source: str,
                         detections: list[dict], crop: Optional[str], location: Optional[dict],
                         request_id: str, snapshot_factory: Callable[[], Optional[str]],
                         reserved: bool = False, cooldown_key: Optional[str] = None) -> dict:
        cfg = self.cfg
        info = {'provider': 'meta_whatsapp_cloud_api', 'enabled': cfg.enabled,
                'status': 'disabled', 'camera_id': camera_id, 'qualifying_count': 0,
                'accepted_count': 0, 'snapshot': None, 'image_url': None,
                'message_statuses': [], 'errors': []}
        if not cfg.enabled:
            return info
        issues = cfg.problems()
        if issues:
            info.update(status='not_configured', errors=issues)
            return info
        if source == 'upload' and not cfg.on_upload:
            info['status'] = 'upload_disabled'
            return info
        qualifying = [d for d in detections if float(d.get('confidence', 0)) >= cfg.min_confidence]
        info['qualifying_count'] = len(qualifying)
        if not qualifying:
            info['status'] = 'below_threshold' if detections else 'no_animals'
            return info
        key = cooldown_key or camera_id
        state = 'ok' if reserved else self._reserve(key)
        if state != 'ok':
            info['status'] = state
            return info
        recipients_accepted = 0
        try:
            snapshot = snapshot_factory()
            info['snapshot'] = snapshot
            message, summary, coords = self._make_message(camera_id, camera_name, source,
                                                          qualifying, crop, location, request_id)
            maps_url = (f'https://www.google.com/maps?q={coords[0]:.6f},{coords[1]:.6f}'
                        if coords else 'Location unavailable')
            for recipient in cfg.recipients:
                try:
                    if cfg.mode == 'session':
                        delivered = await asyncio.to_thread(self._send_session, recipient, message, snapshot, coords, camera_name)
                    else:
                        delivered = await asyncio.to_thread(self._send_template, recipient,
                            f'{camera_id} ({compact_label(camera_name)})', summary,
                            crop or 'Not selected', maps_url, snapshot)
                    info['message_statuses'].extend(delivered)
                    if any(x.get('id') for x in delivered):
                        recipients_accepted += 1
                    for failed in delivered:
                        if failed.get('status') == 'failed':
                            info['errors'].append(str(failed.get('error'))[:200])
                except Exception as exc:
                    log.warning('Meta notification failure for camera %s: %s', camera_id, exc)
                    info['errors'].append(str(exc)[:240])
            info['accepted_count'] = recipients_accepted
            info['status'] = ('accepted_by_meta' if recipients_accepted == len(cfg.recipients) and not info['errors']
                              else 'partially_accepted' if recipients_accepted else 'failed')
            return info
        except Exception as exc:
            log.exception('Unable to prepare Meta WhatsApp alert')
            info['status'] = 'failed'
            info['errors'].append(f'Alert preparation failed: {type(exc).__name__}')
            return info
        finally:
            self._complete(key, recipients_accepted > 0)
