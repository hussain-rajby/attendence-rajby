"""YOLO OpenVINO FP16 person detector with GPU->CPU fallback and IoU tracker."""

from __future__ import annotations

import logging
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from shared.config import get_settings

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TrackedPerson:
    """Single tracked person detection in frame pixel coordinates."""

    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float


@dataclass(slots=True)
class _TrackState:
    track_id: int
    bbox: tuple[float, float, float, float]
    last_seen: float


def _compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter_area
    return inter_area / denom if denom > 0.0 else 0.0


class IoUTracker:
    """Lightweight per-camera greedy IoU tracker."""

    def __init__(self, iou_threshold: float = 0.3, max_age_sec: float = 1.5) -> None:
        self.iou_threshold = iou_threshold
        self.max_age_sec = max_age_sec
        self._next_id = 1
        self._tracks: dict[int, _TrackState] = {}

    def update(
        self,
        detections: list[tuple[float, float, float, float, float]],
        now: float | None = None,
    ) -> list[TrackedPerson]:
        """Match (x1, y1, x2, y2, conf) detections to existing tracks and expire stale ones."""
        ts = time.monotonic() if now is None else now
        expired = [tid for tid, state in self._tracks.items() if ts - state.last_seen > self.max_age_sec]
        for tid in expired:
            del self._tracks[tid]

        unmatched_dets = list(range(len(detections)))
        unmatched_tracks = list(self._tracks.keys())
        assignments: dict[int, int] = {}

        pairs: list[tuple[float, int, int]] = []
        for det_idx in unmatched_dets:
            det_box = detections[det_idx][:4]
            for tid in unmatched_tracks:
                score = _compute_iou(det_box, self._tracks[tid].bbox)
                if score >= self.iou_threshold:
                    pairs.append((score, det_idx, tid))
        pairs.sort(key=lambda item: item[0], reverse=True)

        used_dets: set[int] = set()
        used_tracks: set[int] = set()
        for _, det_idx, tid in pairs:
            if det_idx in used_dets or tid in used_tracks:
                continue
            used_dets.add(det_idx)
            used_tracks.add(tid)
            assignments[det_idx] = tid

        results: list[TrackedPerson] = []
        for det_idx, det in enumerate(detections):
            x1, y1, x2, y2, conf = det
            if det_idx in assignments:
                tid = assignments[det_idx]
                self._tracks[tid].bbox = (x1, y1, x2, y2)
                self._tracks[tid].last_seen = ts
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _TrackState(track_id=tid, bbox=(x1, y1, x2, y2), last_seen=ts)
            results.append(
                TrackedPerson(
                    track_id=tid,
                    x1=int(round(x1)),
                    y1=int(round(y1)),
                    x2=int(round(x2)),
                    y2=int(round(y2)),
                    conf=float(conf),
                )
            )
        return results


def ensure_openvino_model(model_name: str, imgsz: int, cache_dir: Path) -> Path:
    """Ensure an OpenVINO FP16 IR model directory exists inside DATA_DIR/ov_cache."""
    from ultralytics import YOLO

    cache_dir.mkdir(parents=True, exist_ok=True)
    source_path = Path(model_name)
    stem = source_path.stem
    target_dir = cache_dir / f"{stem}_openvino_model"
    if (target_dir / f"{stem}.xml").is_file():
        return target_dir

    # Place downloaded weights under cache_dir to keep the Git repository clean.
    weights_path = source_path if source_path.is_file() else (cache_dir / source_path.name)
    logger.info("Exporting %s to OpenVINO FP16 IR (imgsz=%d)...", weights_path, imgsz)
    model = YOLO(str(weights_path))
    exported = Path(model.export(format="openvino", half=True, imgsz=imgsz))

    if exported.resolve() != target_dir.resolve():
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(exported), str(target_dir))

    logger.info("OpenVINO model cached at %s", target_dir)
    return target_dir


def _candidate_devices(requested: str) -> list[str]:
    norm = (requested or "CPU").strip().upper()
    if norm.startswith("INTEL:"):
        primary = norm.lower()
    elif norm == "GPU":
        primary = "intel:gpu"
    elif norm == "CPU":
        primary = "intel:cpu"
    else:
        primary = norm.lower()

    candidates = [primary]
    for fallback in ("intel:cpu", "cpu"):
        if fallback not in candidates:
            candidates.append(fallback)
    return candidates


class PersonDetector:
    """Shared YOLO OpenVINO FP16 person detector with per-camera IoU trackers."""

    def __init__(
        self,
        model_name: str | None = None,
        imgsz: int | None = None,
        device: str | None = None,
        conf: float | None = None,
    ) -> None:
        settings = get_settings()
        settings.ensure_data_dirs()
        self.model_name = model_name or settings.yolo_model
        self.imgsz = int(imgsz or settings.yolo_imgsz)
        self.conf = float(settings.yolo_conf if conf is None else conf)
        self.requested_device = device or settings.yolo_device

        self._lock = threading.Lock()
        self._trackers: dict[str, IoUTracker] = {}
        self._model: Any = None
        self.active_device: str = "cpu"
        self._load_model(settings.ov_cache_dir)

    def _load_model(self, cache_dir: Path) -> None:
        from ultralytics import YOLO

        ov_dir = ensure_openvino_model(self.model_name, self.imgsz, cache_dir)
        model = YOLO(str(ov_dir), task="detect")
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)

        last_err: Exception | None = None
        for dev in _candidate_devices(self.requested_device):
            try:
                model.predict(
                    source=dummy,
                    imgsz=self.imgsz,
                    conf=self.conf,
                    classes=[0],
                    device=dev,
                    verbose=False,
                )
                self._model = model
                self.active_device = dev
                if dev != _candidate_devices(self.requested_device)[0]:
                    logger.warning(
                        "YOLO OpenVINO fell back from %s to %s.",
                        self.requested_device,
                        dev,
                    )
                else:
                    logger.info("YOLO OpenVINO model ready on device=%s.", dev)
                return
            except Exception as exc:
                last_err = exc
                logger.warning("Failed to initialize YOLO OpenVINO on device=%s: %s", dev, exc)

        raise RuntimeError(f"Unable to run YOLO OpenVINO on any device: {last_err}")

    def _get_tracker(self, camera_id: str) -> IoUTracker:
        tracker = self._trackers.get(camera_id)
        if tracker is None:
            tracker = IoUTracker(iou_threshold=0.3, max_age_sec=1.5)
            self._trackers[camera_id] = tracker
        return tracker

    def detect_and_track(self, camera_id: str, frame_bgr: np.ndarray) -> list[TrackedPerson]:
        """Detect COCO person boxes and update the camera's IoU tracker."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        height, width = frame_bgr.shape[:2]
        with self._lock:
            results = self._model.predict(
                source=frame_bgr,
                imgsz=self.imgsz,
                conf=self.conf,
                classes=[0],
                device=self.active_device,
                verbose=False,
            )

        raw_dets: list[tuple[float, float, float, float, float]] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            for coords, score in zip(xyxy_arr, conf_arr):
                x1 = max(0.0, float(coords[0]))
                y1 = max(0.0, float(coords[1]))
                x2 = min(float(width), float(coords[2]))
                y2 = min(float(height), float(coords[3]))
                if x2 - x1 < 20.0 or y2 - y1 < 30.0:
                    continue
                raw_dets.append((x1, y1, x2, y2, float(score)))

        with self._lock:
            return self._get_tracker(camera_id).update(raw_dets)
