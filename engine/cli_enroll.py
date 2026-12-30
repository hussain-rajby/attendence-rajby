"""CLI batch enrollment tool for employee photos and embeddings."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from shared.config import get_settings
from shared.db import get_default_shift_id, init_db, upsert_employee
from shared.embedder import (
    FaceEmbedder,
    average_embeddings,
    sanitize_emp_id,
    upsert_embeddings_batch,
)
from shared.storage import save_enrollment_photo

logger = logging.getLogger(__name__)

_SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _humanize_name(emp_id: str) -> str:
    return emp_id.replace("_", " ").replace("-", " ").strip() or emp_id


def _collect_employee_photos(input_dir: Path) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = {}
    for entry in sorted(input_dir.iterdir()):
        if entry.is_file() and entry.suffix.lower() in _SUPPORTED_EXTS:
            emp_id = sanitize_emp_id(entry.name)
            grouped.setdefault(emp_id, []).append(entry)
        elif entry.is_dir():
            emp_id = sanitize_emp_id(entry.name)
            photos = [
                child
                for child in sorted(entry.iterdir())
                if child.is_file() and child.suffix.lower() in _SUPPORTED_EXTS
            ]
            if photos:
                grouped.setdefault(emp_id, []).extend(photos)
    return grouped


def enroll_directory(
    input_dir: Path,
    *,
    department: str = "",
    designation: str = "",
    shift_id: int | None = None,
    no_db: bool = False,
) -> int:
    """Enroll all employee photos under input_dir and return process exit code."""
    if not input_dir.is_dir():
        logger.error("Input directory does not exist: %s", input_dir)
        return 1

    settings = get_settings()
    settings.ensure_data_dirs()

    resolved_shift_id: int | None = shift_id
    if not no_db:
        init_db()
        if resolved_shift_id is None:
            resolved_shift_id = get_default_shift_id()

    grouped = _collect_employee_photos(input_dir)
    if not grouped:
        logger.warning("No supported image files found in %s", input_dir)
        return 1

    embedder = FaceEmbedder.get_instance()
    embeddings_to_save: dict[str, np.ndarray] = {}
    enrolled = 0
    skipped = 0
    failed = 0

    for emp_id, photo_paths in grouped.items():
        vectors: list[np.ndarray] = []
        best_avatar: np.ndarray | None = None
        best_area = 0

        for path in photo_paths:
            image = cv2.imread(str(path))
            if image is None or image.size == 0:
                logger.warning("[%s] Could not read image: %s", emp_id, path.name)
                continue
            extracted = embedder.extract_enrollment_embedding(image)
            if extracted is None:
                logger.warning("[%s] No qualifying face detected in: %s", emp_id, path.name)
                continue
            emb, bbox, score = extracted
            vectors.append(emb)
            area = max(0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            if best_avatar is None or area > best_area:
                best_area = area
                best_avatar = image
            logger.info("[%s] Extracted face from %s (det=%.3f)", emp_id, path.name, score)

        if not vectors or best_avatar is None:
            logger.warning("[%s] Skipped (no valid faces across %d image(s)).", emp_id, len(photo_paths))
            skipped += 1
            continue

        try:
            final_emb = average_embeddings(vectors)
            photo_rel_path = save_enrollment_photo(emp_id, best_avatar)
            embeddings_to_save[emp_id] = final_emb
            if not no_db:
                upsert_employee(
                    emp_id=emp_id,
                    full_name=_humanize_name(emp_id),
                    department=department,
                    designation=designation,
                    shift_id=resolved_shift_id,
                    photo_path=photo_rel_path,
                    is_active=True,
                )
            enrolled += 1
            logger.info(
                "[%s] Enrolled using %d/%d image(s) -> %s",
                emp_id,
                len(vectors),
                len(photo_paths),
                photo_rel_path,
            )
        except Exception as exc:
            failed += 1
            logger.exception("[%s] Enrollment failed: %s", emp_id, exc)

    if embeddings_to_save:
        total = upsert_embeddings_batch(settings.embeddings_path, embeddings_to_save)
        logger.info("Updated %s (total enrolled embeddings: %d).", settings.embeddings_path, total)

    print(
        f"\nEnrollment summary: enrolled={enrolled}, skipped={skipped}, failed={failed}, "
        f"db_sync={'off' if no_db else 'on'}"
    )
    return 0 if failed == 0 and enrolled > 0 else 1


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Batch enroll employee face photos.")
    parser.add_argument("--input", required=True, type=Path, help="Folder of employee photos.")
    parser.add_argument("--department", default="", help="Department assigned to enrolled employees.")
    parser.add_argument("--designation", default="", help="Designation assigned to enrolled employees.")
    parser.add_argument("--shift-id", type=int, default=None, help="Override shift_id in dbo.employees.")
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Enroll only to DATA_DIR (employees/ + employee_db.npz) without touching MS SQL.",
    )
    args = parser.parse_args()
    return enroll_directory(
        args.input,
        department=args.department,
        designation=args.designation,
        shift_id=args.shift_id,
        no_db=args.no_db,
    )


if __name__ == "__main__":
    sys.exit(main())
