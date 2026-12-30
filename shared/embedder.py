"""InsightFace + OpenVINO face embedding engine and atomic NPZ store."""

from __future__ import annotations

import ctypes
import logging
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

# Mandatory Windows safeguard: preload openvino.dll BEFORE importing onnxruntime.
_PRELOADED_OPENVINO = False


def _preload_openvino_dlls() -> None:
    global _PRELOADED_OPENVINO
    if _PRELOADED_OPENVINO or os.name != "nt":
        return

    candidates: list[Path] = []
    try:
        import openvino

        candidates.append(Path(openvino.__file__).resolve().parent / "libs")
    except Exception:
        pass
    candidates.append(Path(sys.prefix) / "Lib" / "site-packages" / "openvino" / "libs")

    for libs_dir in candidates:
        if not libs_dir.is_dir():
            continue
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(libs_dir))
        current_path = os.environ.get("PATH", "")
        if str(libs_dir) not in current_path.split(os.pathsep):
            os.environ["PATH"] = f"{libs_dir}{os.pathsep}{current_path}"
        ov_dll = libs_dir / "openvino.dll"
        if ov_dll.is_file():
            ctypes.CDLL(str(ov_dll))
            _PRELOADED_OPENVINO = True
            return


_preload_openvino_dlls()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

from shared.config import get_settings  # noqa: E402
from shared.storage import atomic_replace  # noqa: E402

logger = logging.getLogger(__name__)

_IMAGE_EXT_RE = re.compile(r"\.(?:jpg|jpeg|png|webp|bmp)$", re.IGNORECASE)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_EMBEDDING_DIM = 512
_DB_LOCK = threading.Lock()


def sanitize_safe_id(raw_id: str, label: str = "id") -> str:
    """Validate an identifier safe for filenames and SQL keys."""
    value = (raw_id or "").strip()
    if "/" in value or "\\" in value:
        raise ValueError(f"{label} must not contain path separators: {raw_id!r}")
    if not value or value in {".", ".."} or len(value) > 64 or not _SAFE_ID_RE.match(value):
        raise ValueError(f"Invalid {label}: {raw_id!r}")
    return value


def sanitize_emp_id(raw_id: str) -> str:
    """Strip whitespace and trailing image extensions from an employee ID."""
    value = (raw_id or "").strip()
    if "/" in value or "\\" in value:
        raise ValueError(f"emp_id must not contain path separators: {raw_id!r}")
    while True:
        stripped = _IMAGE_EXT_RE.sub("", value).strip()
        if stripped == value:
            break
        value = stripped
    return sanitize_safe_id(value, label="emp_id")


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 vector."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("Cannot normalize zero or non-finite embedding vector.")
    return arr / norm


def average_embeddings(vectors: list[np.ndarray]) -> np.ndarray:
    """Average multiple embeddings and re-normalize to unit length."""
    if not vectors:
        raise ValueError("At least one embedding vector is required.")
    stacked = np.stack([l2_normalize(vec) for vec in vectors], axis=0)
    mean_vec = stacked.mean(axis=0)
    return l2_normalize(mean_vec)


def _apply_clahe_bgr(image_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


class FaceEmbedder:
    """Thread-safe lazy singleton wrapper around InsightFace buffalo_l."""

    _instance: FaceEmbedder | None = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._app: Any = None
        self._lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> FaceEmbedder:
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _build_providers(self) -> list[Any]:
        settings = get_settings()
        available = set(ort.get_available_providers())
        providers: list[Any] = []
        if "OpenVINOExecutionProvider" in available:
            providers.append(
                (
                    "OpenVINOExecutionProvider",
                    {
                        "device_type": settings.face_device.upper(),
                        "cache_dir": str(settings.ov_cache_dir),
                    },
                )
            )
        else:
            logger.warning(
                "OpenVINOExecutionProvider unavailable (available=%s); using CPUExecutionProvider.",
                sorted(available),
            )
        providers.append("CPUExecutionProvider")
        return providers

    def _ensure_loaded(self) -> Any:
        if self._app is not None:
            return self._app

        _preload_openvino_dlls()
        from insightface.app import FaceAnalysis

        settings = get_settings()
        settings.ensure_data_dirs()
        providers = self._build_providers()
        logger.info(
            "Loading InsightFace buffalo_l (root=%s, providers=%s)...",
            settings.insightface_root,
            [p[0] if isinstance(p, tuple) else p for p in providers],
        )
        app = FaceAnalysis(
            name="buffalo_l",
            root=str(settings.insightface_root),
            providers=providers,
        )
        app.prepare(ctx_id=-1, det_size=(640, 640))
        self._app = app
        logger.info("InsightFace buffalo_l ready.")
        return self._app

    def extract_largest_face(
        self,
        image_bgr: np.ndarray,
        *,
        min_face_size: int | None = None,
        min_det_score: float = 0.5,
        apply_clahe: bool = True,
    ) -> tuple[np.ndarray, tuple[int, int, int, int], float] | None:
        """Detect faces, pick the largest qualifying face, and return (emb, bbox, score)."""
        if image_bgr is None or image_bgr.size == 0:
            return None

        settings = get_settings()
        threshold_px = settings.min_face_size if min_face_size is None else min_face_size
        prepared = _apply_clahe_bgr(image_bgr) if apply_clahe else image_bgr

        with self._lock:
            app = self._ensure_loaded()
            faces = app.get(prepared)

        if not faces:
            return None

        img_h, img_w = image_bgr.shape[:2]
        best_face: Any = None
        best_area = 0.0
        best_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)

        for face in faces:
            det_score = float(getattr(face, "det_score", 0.0))
            if det_score < min_det_score:
                continue
            bbox_raw = getattr(face, "bbox", None)
            if bbox_raw is None or len(bbox_raw) < 4:
                continue
            x1 = max(0, int(round(float(bbox_raw[0]))))
            y1 = max(0, int(round(float(bbox_raw[1]))))
            x2 = min(img_w, int(round(float(bbox_raw[2]))))
            y2 = min(img_h, int(round(float(bbox_raw[3]))))
            width = x2 - x1
            height = y2 - y1
            if min(width, height) < threshold_px:
                continue
            area = float(width * height)
            if area > best_area:
                best_area = area
                best_face = face
                best_bbox = (x1, y1, x2, y2)

        if best_face is None:
            return None

        emb_raw = getattr(best_face, "embedding", None)
        if emb_raw is None:
            return None

        try:
            embedding = l2_normalize(emb_raw)
        except ValueError:
            return None

        det_score = float(getattr(best_face, "det_score", 0.0))
        return embedding, best_bbox, det_score

    def extract_enrollment_embedding(
        self,
        image_bgr: np.ndarray,
    ) -> tuple[np.ndarray, tuple[int, int, int, int], float] | None:
        """Extract face embedding from an enrollment photo with a forgiving size floor."""
        settings = get_settings()
        return self.extract_largest_face(
            image_bgr,
            min_face_size=min(40, settings.min_face_size),
            min_det_score=0.5,
            apply_clahe=True,
        )


def _read_embeddings_dict_unlocked(db_path: Path) -> dict[str, np.ndarray]:
    if not db_path.is_file():
        return {}
    with np.load(db_path, allow_pickle=False) as archive:
        if "emp_ids" not in archive or "embeddings" not in archive:
            return {}
        emp_ids = [str(item) for item in archive["emp_ids"].tolist()]
        matrix = np.asarray(archive["embeddings"], dtype=np.float32)
    result: dict[str, np.ndarray] = {}
    for idx, emp_id in enumerate(emp_ids):
        if idx < len(matrix):
            try:
                result[emp_id] = l2_normalize(matrix[idx])
            except ValueError:
                continue
    return result


def save_embeddings_db(db_path: Path, embeddings_dict: dict[str, np.ndarray]) -> None:
    """Persist embeddings dict atomically to an .npz archive."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if embeddings_dict:
        emp_ids = sorted(embeddings_dict.keys())
        matrix = np.stack([l2_normalize(embeddings_dict[eid]) for eid in emp_ids], axis=0).astype(
            np.float32
        )
    else:
        emp_ids = []
        matrix = np.empty((0, _EMBEDDING_DIM), dtype=np.float32)

    # Temp filename MUST end in .npz so np.savez does not append an extra .npz suffix.
    tmp_path = db_path.with_name(f"{db_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
    try:
        np.savez(
            tmp_path,
            emp_ids=np.asarray(emp_ids, dtype=str),
            embeddings=matrix,
        )
        atomic_replace(tmp_path, db_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def load_embeddings_db(db_path: Path) -> tuple[list[str], np.ndarray]:
    """Load (emp_ids, normalized float32 matrix [N, 512]) safely."""
    with _DB_LOCK:
        mapping = _read_embeddings_dict_unlocked(db_path)
    if not mapping:
        return [], np.empty((0, _EMBEDDING_DIM), dtype=np.float32)
    emp_ids = sorted(mapping.keys())
    matrix = np.stack([mapping[eid] for eid in emp_ids], axis=0).astype(np.float32)
    return emp_ids, matrix


def upsert_embeddings_batch(db_path: Path, updates: dict[str, np.ndarray]) -> int:
    """Atomically merge multiple sanitized employee embeddings into the NPZ store."""
    if not updates:
        return 0
    with _DB_LOCK:
        current = _read_embeddings_dict_unlocked(db_path)
        for raw_id, emb in updates.items():
            emp_id = sanitize_emp_id(raw_id)
            current[emp_id] = l2_normalize(emb)
        save_embeddings_db(db_path, current)
        return len(current)


def upsert_employee_embedding(db_path: Path, emp_id: str, embedding: np.ndarray) -> int:
    """Atomically upsert a single employee embedding into the NPZ store."""
    return upsert_embeddings_batch(db_path, {emp_id: embedding})
