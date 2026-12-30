"""Centralized environment settings and runtime DATA_DIR path resolution."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_env_files() -> tuple[str, ...]:
    candidates = [Path.cwd() / ".env", _REPO_ROOT / ".env"]
    seen: list[str] = []
    for path in candidates:
        resolved = str(path.resolve())
        if resolved not in seen:
            seen.append(resolved)
    return tuple(seen)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=_resolve_env_files(),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # MS SQL Server (central OMS database)
    mssql_host: str = "192.168.10.8"
    mssql_port: int = Field(default=1433, ge=1, le=65535)
    mssql_user: str = "sa"
    mssql_password: str = ""
    mssql_database: str = "OMS"

    # Runtime data directory (isolated outside Git on production server)
    data_dir: Path = Path("./data")

    # Inference & vision settings
    yolo_model: str = "yolo26n.pt"
    yolo_imgsz: int = Field(default=480, ge=160, le=1280)
    yolo_device: str = "GPU"
    yolo_conf: float = Field(default=0.35, ge=0.05, le=0.95)
    face_device: str = "CPU"
    similarity_threshold: float = Field(default=0.42, ge=0.1, le=0.99)
    min_face_size: int = Field(default=60, ge=20, le=512)
    target_fps: float = Field(default=8.0, gt=0.5, le=30.0)
    preview_fps: float = Field(default=6.0, gt=0.5, le=30.0)
    enable_live_preview: bool = True

    # Attendance deduplication
    dedup_mode: Literal["cooldown", "daily"] = "cooldown"
    event_dedup_sec: int = Field(default=30, ge=1, le=86400)

    # Snapshot storage backend
    snapshot_storage: Literal["sql", "disk", "s3"] = "sql"

    # Optional S3 / SeaweedFS storage configuration
    s3_endpoint_url: str = ""
    s3_bucket: str = "attendance-snapshots"
    s3_access_key: str = ""
    s3_secret_key: str = ""
    s3_region: str = "us-east-1"

    # Initial admin user seed (used by init_db when dbo.admin_users is empty)
    admin_default_user: str = "admin"
    admin_default_password: str = ""

    # Fallback comma-separated RTSP URLs
    rtsp_urls: str = ""

    @property
    def resolved_data_dir(self) -> Path:
        path = self.data_dir.expanduser()
        if not path.is_absolute():
            path = (_REPO_ROOT / path).resolve()
        return path

    @property
    def employees_dir(self) -> Path:
        return self.resolved_data_dir / "employees"

    @property
    def snapshots_dir(self) -> Path:
        return self.resolved_data_dir / "snapshots"

    @property
    def previews_dir(self) -> Path:
        return self.resolved_data_dir / "previews"

    @property
    def ov_cache_dir(self) -> Path:
        return self.resolved_data_dir / "ov_cache"

    @property
    def insightface_root(self) -> Path:
        return self.ov_cache_dir / "insightface"

    @property
    def embeddings_path(self) -> Path:
        return self.resolved_data_dir / "employee_db.npz"

    @property
    def rtsp_url_list(self) -> list[str]:
        return [item.strip() for item in self.rtsp_urls.split(",") if item.strip()]

    def ensure_data_dirs(self) -> None:
        """Create all required runtime directories under DATA_DIR."""
        for directory in (
            self.resolved_data_dir,
            self.employees_dir,
            self.snapshots_dir,
            self.previews_dir,
            self.ov_cache_dir,
            self.insightface_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached singleton Settings instance."""
    settings = Settings()
    return settings
