"""Face recognition with hot-reloaded NPZ embeddings, track locking, and deduplication."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from shared.config import get_settings
from shared.embedder import FaceEmbedder, load_embeddings_db

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RecognitionMatch:
    """Result returned when a face matches an enrolled employee."""

    emp_id: str
    score: float
    face_crop_bgr: np.ndarray
    face_bbox_rel: tuple[int, int, int, int]
    should_log: bool


class FaceRecognizer:
    """Hot-reloading InsightFace recognizer with track locking and cooldown/daily dedup."""

    def __init__(
        self,
        db_path: Path | None = None,
        embedder: FaceEmbedder | None = None,
        poll_interval_sec: float = 3.0,
        retry_backoff_sec: float = 0.5,
        track_lock_ttl_sec: float = 300.0,
    ) -> None:
        settings = get_settings()
        self.db_path = db_path or settings.embeddings_path
        self.embedder = embedder or FaceEmbedder.get_instance()
        self.threshold = float(settings.similarity_threshold)
        self.dedup_mode = settings.dedup_mode
        self.cooldown_sec = float(settings.event_dedup_sec)
        self.poll_interval_sec = poll_interval_sec
        self.retry_backoff_sec = retry_backoff_sec
        self.track_lock_ttl_sec = track_lock_ttl_sec

        self._lock = threading.Lock()
        self._emp_ids: list[str] = []
        self._matrix: np.ndarray = np.empty((0, 512), dtype=np.float32)
        self._last_mtime: float = -1.0
        self._last_poll: float = 0.0

        # Track locks: positively matched tracks stay locked so walk-bys aren't re-embedded.
        self._matched_tracks: dict[tuple[str, int], tuple[str, float, float]] = {}
        self._retry_after: dict[tuple[str, int], float] = {}

        # Deduplication state
        self._last_logged_ts: dict[str, float] = {}
        self._daily_logged: set[tuple[str, str]] = set()
        self._last_prune: float = 0.0

        self.reload_if_changed(force=True)

    @property
    def enrolled_count(self) -> int:
        with self._lock:
            return len(self._emp_ids)

    def seed_daily_dedup(self, emp_ids: set[str], day_str: str) -> None:
        """Pre-populate daily dedup set from MS SQL on startup."""
        with self._lock:
            for emp_id in emp_ids:
                self._daily_logged.add((emp_id, day_str))
        logger.info("Seeded daily dedup set with %d employee(s) for %s.", len(emp_ids), day_str)

    def reload_if_changed(self, force: bool = False) -> None:
        """Poll employee_db.npz mtime and hot-reload atomically when updated."""
        now = time.monotonic()
        if not force and (now - self._last_poll) < self.poll_interval_sec:
            return
        self._last_poll = now

        if not self.db_path.is_file():
            with self._lock:
                if self._emp_ids:
                    self._emp_ids = []
                    self._matrix = np.empty((0, 512), dtype=np.float32)
                    self._last_mtime = -1.0
                    logger.warning("Embeddings DB %s removed; cleared in-memory index.", self.db_path)
            return

        try:
            mtime = self.db_path.stat().st_mtime
        except OSError:
            return

        if not force and mtime == self._last_mtime:
            return

        try:
            emp_ids, matrix = load_embeddings_db(self.db_path)
        except Exception as exc:
            logger.warning("Failed to reload embeddings DB %s: %s", self.db_path, exc)
            return

        with self._lock:
            self._emp_ids = emp_ids
            self._matrix = matrix
            self._last_mtime = mtime
        logger.info("Loaded %d enrolled embedding(s) from %s.", len(emp_ids), self.db_path)

    def _prune_stale_state(self, now: float) -> None:
        if now - self._last_prune < 30.0:
            return
        self._last_prune = now
        stale_matched = [
            key
            for key, (_, _, matched_at) in self._matched_tracks.items()
            if now - matched_at > self.track_lock_ttl_sec
        ]
        for key in stale_matched:
            del self._matched_tracks[key]
        stale_retries = [key for key, until in self._retry_after.items() if now > until + 10.0]
        for key in stale_retries:
            del self._retry_after[key]

    def get_locked_label(self, camera_id: str, track_id: int) -> tuple[str, float] | None:
        """Return (emp_id, score) if this walk-by track was already positively recognized."""
        with self._lock:
            entry = self._matched_tracks.get((camera_id, track_id))
            if entry is None:
                return None
            return entry[0], entry[1]

    def _should_log_event(self, emp_id: str, event_dt: datetime, now_mono: float) -> bool:
        if self.dedup_mode == "daily":
            key = (emp_id, event_dt.strftime("%Y-%m-%d"))
            if key in self._daily_logged:
                return False
            self._daily_logged.add(key)
            return True

        last_ts = self._last_logged_ts.get(emp_id)
        if last_ts is not None and (now_mono - last_ts) < self.cooldown_sec:
            return False
        self._last_logged_ts[emp_id] = now_mono
        return True

    def recognize_person_crop(
        self,
        camera_id: str,
        track_id: int,
        crop_bgr: np.ndarray,
        event_dt: datetime | None = None,
    ) -> RecognitionMatch | None:
        """Run face embedding + cosine match for a person crop unless track is locked/backed off."""
        self.reload_if_changed()
        now = time.monotonic()
        track_key = (camera_id, track_id)

        with self._lock:
            self._prune_stale_state(now)
            if track_key in self._matched_tracks:
                return None
            retry_until = self._retry_after.get(track_key, 0.0)
            if now < retry_until:
                return None
            emp_ids = self._emp_ids
            matrix = self._matrix

        if len(emp_ids) == 0 or matrix.shape[0] == 0:
            return None

        extracted = self.embedder.extract_largest_face(crop_bgr)
        if extracted is None:
            with self._lock:
                self._retry_after[track_key] = now + self.retry_backoff_sec
            return None

        embedding, face_bbox, _det_score = extracted
        scores = matrix @ embedding
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])

        if best_score < self.threshold:
            with self._lock:
                self._retry_after[track_key] = now + self.retry_backoff_sec
            return None

        emp_id = emp_ids[best_idx]
        x1, y1, x2, y2 = face_bbox
        crop_h, crop_w = crop_bgr.shape[:2]
        pad_x = int(round((x2 - x1) * 0.2))
        pad_y = int(round((y2 - y1) * 0.2))
        fx1 = max(0, x1 - pad_x)
        fy1 = max(0, y1 - pad_y)
        fx2 = min(crop_w, x2 + pad_x)
        fy2 = min(crop_h, y2 + pad_y)
        face_crop = crop_bgr[fy1:fy2, fx1:fx2].copy()

        ts = datetime.now() if event_dt is None else event_dt
        with self._lock:
            self._matched_tracks[track_key] = (emp_id, best_score, now)
            self._retry_after.pop(track_key, None)
            should_log = self._should_log_event(emp_id, ts, now)

        return RecognitionMatch(
            emp_id=emp_id,
            score=best_score,
            face_crop_bgr=face_crop,
            face_bbox_rel=face_bbox,
            should_log=should_log,
        )
