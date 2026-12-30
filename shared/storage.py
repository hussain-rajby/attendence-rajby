"""Atomic file operations, JPEG encoding, preview writing, and snapshot storage."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from shared.config import get_settings

logger = logging.getLogger(__name__)

_SAFE_STEM_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_S3_CLIENT: Any = None
_S3_LOCK = threading.Lock()


def _validate_file_id(raw_id: str, label: str = "id") -> str:
    value = raw_id.strip()
    if not value or value in {".", ".."} or len(value) > 64 or not _SAFE_STEM_RE.match(value):
        raise ValueError(f"Invalid {label}: {raw_id!r}")
    return value


def _ensure_within(parent: Path, target: Path) -> Path:
    parent_resolved = parent.resolve()
    target_resolved = target.resolve()
    if not target_resolved.is_relative_to(parent_resolved):
        raise ValueError(f"Path escapes base directory: {target_resolved}")
    return target_resolved


def atomic_replace(src: Path, dst: Path, retries: int = 5, delay: float = 0.02) -> None:
    """Atomically replace dst with src, retrying transient Windows file locks."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_error: PermissionError | None = None
    try:
        for attempt in range(retries):
            try:
                os.replace(src, dst)
                return
            except PermissionError as exc:
                last_error = exc
                if attempt == retries - 1:
                    raise
                time.sleep(delay * (attempt + 1))
        if last_error is not None:
            raise last_error
    except Exception:
        try:
            if src.exists():
                src.unlink()
        except OSError:
            pass
        raise


def resize_and_encode_jpeg(image_bgr: np.ndarray, max_size: int, quality: int) -> bytes:
    """Resize BGR image preserving aspect ratio (no upscaling) and encode as JPEG."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Cannot encode an empty image.")

    height, width = image_bgr.shape[:2]
    largest = max(height, width)
    resized = image_bgr
    if largest > max_size:
        scale = max_size / float(largest)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(
        ".jpg",
        resized,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise RuntimeError("OpenCV failed to encode JPEG image.")
    return encoded.tobytes()


def write_bytes_atomic(dst: Path, payload: bytes) -> None:
    """Write bytes to a unique sibling temp file and atomically replace dst."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f"{dst.stem}.{os.getpid()}.{threading.get_ident()}.tmp{dst.suffix}")
    tmp_path.write_bytes(payload)
    atomic_replace(tmp_path, dst)


def save_enrollment_photo(emp_id: str, image_bgr: np.ndarray) -> str:
    """Save compressed 256px JPEG avatar under DATA_DIR/employees/{emp_id}.jpg."""
    safe_id = _validate_file_id(emp_id, label="emp_id")
    settings = get_settings()
    settings.ensure_data_dirs()
    dst = _ensure_within(settings.employees_dir, settings.employees_dir / f"{safe_id}.jpg")
    jpeg_bytes = resize_and_encode_jpeg(image_bgr, max_size=256, quality=80)
    write_bytes_atomic(dst, jpeg_bytes)
    return f"employees/{safe_id}.jpg"


def load_enrollment_photo(emp_id: str) -> bytes | None:
    """Read an employee enrollment JPEG from DATA_DIR/employees."""
    safe_id = _validate_file_id(emp_id, label="emp_id")
    settings = get_settings()
    path = _ensure_within(settings.employees_dir, settings.employees_dir / f"{safe_id}.jpg")
    if not path.is_file():
        return None
    return path.read_bytes()


def write_preview_frame(
    camera_id: str,
    annotated_bgr: np.ndarray,
    max_width: int = 960,
    quality: int = 72,
) -> Path:
    """Atomically write an annotated preview JPEG to DATA_DIR/previews/{camera_id}.jpg."""
    safe_id = _validate_file_id(camera_id, label="camera_id")
    settings = get_settings()
    settings.previews_dir.mkdir(parents=True, exist_ok=True)
    dst = _ensure_within(settings.previews_dir, settings.previews_dir / f"{safe_id}.jpg")
    jpeg_bytes = resize_and_encode_jpeg(annotated_bgr, max_size=max_width, quality=quality)
    write_bytes_atomic(dst, jpeg_bytes)
    return dst


def read_preview_frame(camera_id: str) -> bytes | None:
    """Read the latest annotated preview JPEG for a camera."""
    safe_id = _validate_file_id(camera_id, label="camera_id")
    settings = get_settings()
    path = _ensure_within(settings.previews_dir, settings.previews_dir / f"{safe_id}.jpg")
    if not path.is_file():
        return None
    return path.read_bytes()


def _get_s3_client() -> Any:
    global _S3_CLIENT
    if _S3_CLIENT is not None:
        return _S3_CLIENT
    with _S3_LOCK:
        if _S3_CLIENT is None:
            import boto3

            settings = get_settings()
            kwargs: dict[str, Any] = {"region_name": settings.s3_region or "us-east-1"}
            if settings.s3_endpoint_url:
                kwargs["endpoint_url"] = settings.s3_endpoint_url
            if settings.s3_access_key and settings.s3_secret_key:
                kwargs["aws_access_key_id"] = settings.s3_access_key
                kwargs["aws_secret_access_key"] = settings.s3_secret_key
            _S3_CLIENT = boto3.client("s3", **kwargs)
    return _S3_CLIENT


def save_snapshot(face_crop_bgr: np.ndarray | None, ts: datetime) -> tuple[str | None, bytes | None]:
    """Persist a 160px JPEG face crop according to SNAPSHOT_STORAGE (sql|disk|s3)."""
    if face_crop_bgr is None or face_crop_bgr.size == 0:
        return None, None

    settings = get_settings()
    jpeg_bytes = resize_and_encode_jpeg(face_crop_bgr, max_size=160, quality=75)
    mode = settings.snapshot_storage

    if mode == "sql":
        return None, jpeg_bytes

    day_str = ts.strftime("%Y-%m-%d")
    filename = f"{uuid.uuid4().hex}.jpg"

    if mode == "disk":
        day_dir = _ensure_within(settings.snapshots_dir, settings.snapshots_dir / day_str)
        day_dir.mkdir(parents=True, exist_ok=True)
        dst = _ensure_within(settings.snapshots_dir, day_dir / filename)
        write_bytes_atomic(dst, jpeg_bytes)
        return f"{day_str}/{filename}", None

    if mode == "s3":
        if not settings.s3_bucket:
            raise RuntimeError("S3_BUCKET must be configured when SNAPSHOT_STORAGE=s3.")
        object_key = f"snapshots/{day_str}/{filename}"
        client = _get_s3_client()
        client.put_object(
            Bucket=settings.s3_bucket,
            Key=object_key,
            Body=jpeg_bytes,
            ContentType="image/jpeg",
        )
        return object_key, None

    raise ValueError(f"Unsupported SNAPSHOT_STORAGE mode: {mode!r}")


def load_snapshot_bytes(snapshot_key: str | None) -> bytes | None:
    """Load a snapshot from disk or S3 by snapshot_key."""
    if not snapshot_key:
        return None

    settings = get_settings()
    if settings.snapshot_storage == "s3":
        client = _get_s3_client()
        response = client.get_object(Bucket=settings.s3_bucket, Key=snapshot_key)
        return response["Body"].read()

    path = _ensure_within(settings.snapshots_dir, settings.snapshots_dir / snapshot_key)
    if not path.is_file():
        return None
    return path.read_bytes()
