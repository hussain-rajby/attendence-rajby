"""Real-time multi-camera CCTV attendance engine worker."""

from __future__ import annotations

import os

# Mandatory safeguard: force RTSP over TCP with low latency BEFORE importing cv2.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp|fflags;nobuffer|max_delay;500000"
)

import argparse  # noqa: E402
import logging  # noqa: E402
import queue  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from datetime import datetime  # noqa: E402
from typing import Any  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from engine.detector import PersonDetector, TrackedPerson  # noqa: E402
from engine.recognizer import FaceRecognizer  # noqa: E402
from shared.config import get_settings  # noqa: E402
from shared.db import (  # noqa: E402
    get_logged_emp_ids_for_date,
    init_db,
    insert_attendance_log,
    list_cameras,
)
from shared.embedder import sanitize_safe_id  # noqa: E402
from shared.storage import save_snapshot, write_preview_frame  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AttendanceEvent:
    """Queued recognition event awaiting background DB/snapshot persistence."""

    camera_id: str
    emp_id: str
    confidence: float
    event_dt: datetime
    face_crop_bgr: np.ndarray


def _crop_upper_person_roi(frame: np.ndarray, person: TrackedPerson) -> np.ndarray:
    """Extract padded upper-body/head region for faster, sharper face recognition."""
    frame_h, frame_w = frame.shape[:2]
    box_w = max(1, person.x2 - person.x1)
    box_h = max(1, person.y2 - person.y1)

    pad_x = int(round(box_w * 0.25))
    pad_top = int(round(box_h * 0.15))
    # Upper 60% of the person box contains the head and shoulders in CCTV views.
    upper_y2 = person.y1 + int(round(box_h * (0.60 if box_h >= 120 else 1.0)))

    cx1 = max(0, person.x1 - pad_x)
    cy1 = max(0, person.y1 - pad_top)
    cx2 = min(frame_w, person.x2 + pad_x)
    cy2 = min(frame_h, upper_y2 + int(round(box_h * 0.10)))
    return frame[cy1:cy2, cx1:cx2]


def _draw_overlay(
    frame: np.ndarray,
    camera_label: str,
    tracks: list[tuple[TrackedPerson, tuple[str, float] | None]],
    event_dt: datetime,
) -> np.ndarray:
    canvas = frame.copy()
    for person, match in tracks:
        if match is not None:
            emp_id, score = match
            color = (64, 214, 118)  # emerald green
            label = f"{emp_id} ({score:.2f})"
        else:
            color = (45, 191, 245)  # amber
            label = f"ID:{person.track_id}"
        cv2.rectangle(canvas, (person.x1, person.y1), (person.x2, person.y2), color, 2)
        text_y = max(18, person.y1 - 8)
        cv2.putText(
            canvas,
            label,
            (person.x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    hud = f"{camera_label} | {event_dt.strftime('%Y-%m-%d %H:%M:%S')}"
    cv2.rectangle(canvas, (8, 8), (min(canvas.shape[1] - 8, 8 + len(hud) * 9), 34), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        hud,
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


class _LatestFrameReader:
    """Continuously drains an RTSP VideoCapture so inference always gets the newest frame."""

    def __init__(self, cap: cv2.VideoCapture, stop_event: threading.Event) -> None:
        self._cap = cap
        self._stop_event = stop_event
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._alive = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        consecutive_failures = 0
        try:
            while not self._stop_event.is_set():
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= 10:
                        break
                    time.sleep(0.05)
                    continue
                consecutive_failures = 0
                with self._lock:
                    self._frame = frame
        finally:
            self._alive = False

    @property
    def alive(self) -> bool:
        return self._alive

    def read_latest(self) -> np.ndarray | None:
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def join(self, timeout: float = 2.0) -> None:
        self._thread.join(timeout=timeout)


class CameraWorker(threading.Thread):
    """Per-camera reconnect, detection, recognition, and preview writer loop."""

    def __init__(
        self,
        *,
        camera_id: str,
        label: str,
        rtsp_url: str,
        detector: PersonDetector,
        recognizer: FaceRecognizer,
        event_queue: queue.Queue[AttendanceEvent],
        stop_event: threading.Event,
        dry_run: bool = False,
    ) -> None:
        super().__init__(name=f"cam-{camera_id}", daemon=True)
        self.camera_id = sanitize_safe_id(camera_id, label="camera_id")
        self.label = label
        self.rtsp_url = rtsp_url
        self.detector = detector
        self.recognizer = recognizer
        self.event_queue = event_queue
        self.stop_event = stop_event
        self.dry_run = dry_run

        settings = get_settings()
        self.target_interval = 1.0 / max(0.5, float(settings.target_fps))
        self.preview_interval = 1.0 / max(0.5, float(settings.preview_fps))
        self.enable_preview = bool(settings.enable_live_preview)

    def _open_capture(self) -> cv2.VideoCapture:
        source: int | str = int(self.rtsp_url) if self.rtsp_url.isdigit() else self.rtsp_url
        if isinstance(source, int):
            cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def run(self) -> None:
        backoff_sec = 1.0
        while not self.stop_event.is_set():
            cap: cv2.VideoCapture | None = None
            reader: _LatestFrameReader | None = None
            reader_stop = threading.Event()
            try:
                logger.info("[%s] Connecting to %s", self.camera_id, self.rtsp_url)
                cap = self._open_capture()
                if not cap.isOpened():
                    raise RuntimeError("VideoCapture failed to open stream.")

                reader = _LatestFrameReader(cap, reader_stop)
                backoff_sec = 1.0
                last_infer = 0.0
                last_preview = 0.0
                logger.info("[%s] Stream connected.", self.camera_id)

                while not self.stop_event.is_set() and reader.alive:
                    now = time.monotonic()
                    if now - last_infer < self.target_interval:
                        time.sleep(0.01)
                        continue

                    frame = reader.read_latest()
                    if frame is None:
                        time.sleep(0.02)
                        continue

                    last_infer = now
                    event_dt = datetime.now()
                    persons = self.detector.detect_and_track(self.camera_id, frame)
                    overlay_items: list[tuple[TrackedPerson, tuple[str, float] | None]] = []

                    for person in persons:
                        locked = self.recognizer.get_locked_label(self.camera_id, person.track_id)
                        if locked is not None:
                            overlay_items.append((person, locked))
                            continue

                        crop = _crop_upper_person_roi(frame, person)
                        match = self.recognizer.recognize_person_crop(
                            self.camera_id,
                            person.track_id,
                            crop,
                            event_dt=event_dt,
                        )
                        if match is None:
                            overlay_items.append((person, None))
                            continue

                        overlay_items.append((person, (match.emp_id, match.score)))
                        if match.should_log:
                            if self.dry_run:
                                logger.info(
                                    "[DRY-RUN][%s] MATCH emp_id=%s score=%.3f at %s",
                                    self.camera_id,
                                    match.emp_id,
                                    match.score,
                                    event_dt.strftime("%Y-%m-%d %H:%M:%S"),
                                )
                            else:
                                event = AttendanceEvent(
                                    camera_id=self.camera_id,
                                    emp_id=match.emp_id,
                                    confidence=match.score,
                                    event_dt=event_dt,
                                    face_crop_bgr=match.face_crop_bgr,
                                )
                                try:
                                    self.event_queue.put_nowait(event)
                                except queue.Full:
                                    logger.warning(
                                        "[%s] Writer queue full (500); dropped event for %s.",
                                        self.camera_id,
                                        match.emp_id,
                                    )

                    if self.enable_preview and (now - last_preview) >= self.preview_interval:
                        annotated = _draw_overlay(frame, self.label, overlay_items, event_dt)
                        try:
                            write_preview_frame(self.camera_id, annotated)
                        except Exception as exc:
                            logger.debug("[%s] Preview write failed: %s", self.camera_id, exc)
                        last_preview = now

                if not self.stop_event.is_set():
                    logger.warning("[%s] Stream ended; reconnecting in %.1fs.", self.camera_id, backoff_sec)
            except Exception as exc:
                if not self.stop_event.is_set():
                    logger.warning(
                        "[%s] Stream error (%s); retrying in %.1fs.",
                        self.camera_id,
                        exc,
                        backoff_sec,
                    )
            finally:
                reader_stop.set()
                if reader is not None:
                    reader.join(timeout=2.0)
                if cap is not None:
                    cap.release()

            if self.stop_event.wait(backoff_sec):
                break
            backoff_sec = min(30.0, backoff_sec * 2.0)


def _writer_loop(
    event_queue: queue.Queue[AttendanceEvent],
    stop_event: threading.Event,
) -> None:
    """Background consumer persisting snapshots and attendance rows to MS SQL."""
    while not stop_event.is_set() or not event_queue.empty():
        try:
            event = event_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            snapshot_key, photo_bytes = save_snapshot(event.face_crop_bgr, event.event_dt)
            log_id = insert_attendance_log(
                iso_time=event.event_dt,
                camera_id=event.camera_id,
                emp_id=event.emp_id,
                confidence=event.confidence,
                snapshot_key=snapshot_key,
                photo_bytes=photo_bytes,
                source="CAMERA",
            )
            logger.info(
                "Logged attendance id=%d emp_id=%s cam=%s conf=%.3f",
                log_id,
                event.emp_id,
                event.camera_id,
                event.confidence,
            )
        except Exception as exc:
            logger.exception(
                "Failed to persist event emp_id=%s cam=%s: %s",
                event.emp_id,
                event.camera_id,
                exc,
            )
        finally:
            event_queue.task_done()


def _load_camera_configs(dry_run: bool) -> list[dict[str, Any]]:
    settings = get_settings()
    if not dry_run:
        cameras = list_cameras(enabled_only=True)
        if cameras:
            return cameras
        logger.warning("No enabled cameras in dbo.cameras; falling back to RTSP_URLS.")

    fallback: list[dict[str, Any]] = []
    for idx, url in enumerate(settings.rtsp_url_list, start=1):
        cam_id = f"cam_{idx:02d}"
        fallback.append({"camera_id": cam_id, "label": cam_id, "rtsp_url": url})
    return fallback


def run_engine(dry_run: bool = False) -> int:
    settings = get_settings()
    settings.ensure_data_dirs()

    if not dry_run:
        init_db()

    cameras = _load_camera_configs(dry_run=dry_run)
    if not cameras:
        logger.error("No cameras configured. Add rows to dbo.cameras or set RTSP_URLS in .env.")
        return 1

    detector = PersonDetector()
    recognizer = FaceRecognizer()

    if not dry_run and settings.dedup_mode == "daily":
        today_str = datetime.now().strftime("%Y-%m-%d")
        logged_today = get_logged_emp_ids_for_date(today_str)
        recognizer.seed_daily_dedup(logged_today, today_str)

    stop_event = threading.Event()
    event_queue: queue.Queue[AttendanceEvent] = queue.Queue(maxsize=500)

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d; shutting down gracefully...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    writer_thread: threading.Thread | None = None
    if not dry_run:
        writer_thread = threading.Thread(
            target=_writer_loop,
            args=(event_queue, stop_event),
            name="db-writer",
            daemon=True,
        )
        writer_thread.start()

    workers = [
        CameraWorker(
            camera_id=str(cam["camera_id"]),
            label=str(cam.get("label") or cam["camera_id"]),
            rtsp_url=str(cam["rtsp_url"]),
            detector=detector,
            recognizer=recognizer,
            event_queue=event_queue,
            stop_event=stop_event,
            dry_run=dry_run,
        )
        for cam in cameras
    ]
    for worker in workers:
        worker.start()

    logger.info(
        "Engine started (%s): cameras=%d, yolo_device=%s, enrolled=%d, preview=%s",
        "DRY-RUN" if dry_run else "LIVE",
        len(workers),
        detector.active_device,
        recognizer.enrolled_count,
        settings.enable_live_preview,
    )

    try:
        while not stop_event.is_set():
            time.sleep(0.5)
    finally:
        stop_event.set()
        for worker in workers:
            worker.join(timeout=5.0)
        if writer_thread is not None:
            writer_thread.join(timeout=10.0)
        logger.info("Engine stopped cleanly.")
    return 0


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Real-time CCTV attendance vision engine.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run detection/recognition and preview frames using RTSP_URLS without MS SQL writes.",
    )
    args = parser.parse_args()
    return run_engine(dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
