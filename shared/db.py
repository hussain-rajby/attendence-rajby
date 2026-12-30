"""Thread-safe MS SQL Server (pyodbc) data layer for the OMS database."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from datetime import date, datetime, time
from typing import Any, Iterator

import pyodbc
from passlib.context import CryptContext

from shared.config import get_settings

logger = logging.getLogger(__name__)

_PWD_CONTEXT = CryptContext(schemes=["bcrypt"], deprecated="auto")


def detect_odbc_driver() -> str:
    """Locate the preferred SQL Server ODBC driver installed on this machine."""
    installed = list(pyodbc.drivers())
    for preferred in ("ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server"):
        if preferred in installed:
            return preferred
    raise RuntimeError(
        "No compatible SQL Server ODBC driver found. "
        f"Install 'ODBC Driver 18 for SQL Server'. Detected drivers: {installed}"
    )


def _build_connection_string() -> str:
    settings = get_settings()
    driver = detect_odbc_driver()
    return (
        f"DRIVER={{{driver}}};"
        f"SERVER={settings.mssql_host},{settings.mssql_port};"
        f"DATABASE={settings.mssql_database};"
        f"UID={settings.mssql_user};"
        f"PWD={settings.mssql_password};"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;"
        "Connection Timeout=10;"
    )


@contextmanager
def db_cursor(commit: bool = False) -> Iterator[pyodbc.Cursor]:
    """Open a short-lived thread-safe pyodbc connection and yield its cursor."""
    conn = pyodbc.connect(_build_connection_string(), autocommit=False)
    cursor = conn.cursor()
    try:
        yield cursor
        if commit:
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()


def format_iso_dt(value: datetime | str | None) -> str | None:
    """Format SQL DATETIME2 values as naive local ISO-8601 strings (no Z suffix)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%dT%H:%M:%S")
    return str(value)


def format_sql_time(value: time | str | None) -> str | None:
    """Format SQL TIME values as HH:MM:SS strings."""
    if value is None:
        return None
    if isinstance(value, time):
        return value.strftime("%H:%M:%S")
    return str(value)[:8]


def _rows_to_dicts(cursor: pyodbc.Cursor) -> list[dict[str, Any]]:
    columns = [col[0] for col in cursor.description]
    rows: list[dict[str, Any]] = []
    for row in cursor.fetchall():
        record: dict[str, Any] = {}
        for col, val in zip(columns, row):
            if isinstance(val, datetime):
                record[col] = format_iso_dt(val)
            elif isinstance(val, time):
                record[col] = format_sql_time(val)
            elif isinstance(val, date):
                record[col] = val.isoformat()
            else:
                record[col] = val
        rows.append(record)
    return rows


def hash_password(plain_password: str) -> str:
    """Hash a password using bcrypt (compatible with passlib + bcrypt<4.1.0)."""
    return _PWD_CONTEXT.hash(plain_password)


def init_db() -> None:
    """Create all OMS attendance tables/indexes idempotently and seed defaults."""
    settings = get_settings()
    ddl_statements = [
        """
        IF OBJECT_ID('dbo.shifts', 'U') IS NULL
        BEGIN
            CREATE TABLE dbo.shifts (
                shift_id INT IDENTITY(1,1) PRIMARY KEY,
                shift_name NVARCHAR(100) NOT NULL UNIQUE,
                start_time TIME(0) NOT NULL,
                end_time TIME(0) NOT NULL,
                grace_minutes INT NOT NULL DEFAULT 15
            );
        END
        """,
        """
        IF OBJECT_ID('dbo.employees', 'U') IS NULL
        BEGIN
            CREATE TABLE dbo.employees (
                emp_id NVARCHAR(64) PRIMARY KEY,
                full_name NVARCHAR(150) NOT NULL,
                department NVARCHAR(100) NOT NULL DEFAULT '',
                designation NVARCHAR(100) NOT NULL DEFAULT '',
                shift_id INT NOT NULL FOREIGN KEY REFERENCES dbo.shifts(shift_id),
                photo_path NVARCHAR(500) NULL,
                is_active BIT NOT NULL DEFAULT 1,
                created_at DATETIME2(0) NOT NULL DEFAULT SYSDATETIME()
            );
        END
        """,
        """
        IF OBJECT_ID('dbo.cameras', 'U') IS NULL
        BEGIN
            CREATE TABLE dbo.cameras (
                camera_id NVARCHAR(64) PRIMARY KEY,
                label NVARCHAR(150) NOT NULL,
                rtsp_url NVARCHAR(500) NOT NULL,
                doorway NVARCHAR(50) NOT NULL DEFAULT 'BOTH',
                is_enabled BIT NOT NULL DEFAULT 1
            );
        END
        """,
        """
        IF OBJECT_ID('dbo.attendance_logs', 'U') IS NULL
        BEGIN
            CREATE TABLE dbo.attendance_logs (
                id BIGINT IDENTITY(1,1) PRIMARY KEY,
                iso_time DATETIME2(0) NOT NULL,
                camera_id NVARCHAR(64) NOT NULL,
                emp_id NVARCHAR(64) NOT NULL,
                confidence FLOAT NOT NULL,
                snapshot_key NVARCHAR(500) NULL,
                original_time DATETIME2(0) NULL,
                source NVARCHAR(32) NOT NULL DEFAULT 'CAMERA',
                is_deleted BIT NOT NULL DEFAULT 0,
                edited_by NVARCHAR(100) NULL,
                edit_reason NVARCHAR(500) NULL
            );
        END
        """,
        """
        IF NOT EXISTS (
            SELECT 1 FROM sys.indexes
            WHERE name = 'IX_attendance_logs_iso_time'
              AND object_id = OBJECT_ID('dbo.attendance_logs')
        )
        BEGIN
            CREATE NONCLUSTERED INDEX IX_attendance_logs_iso_time
            ON dbo.attendance_logs (iso_time DESC);
        END
        """,
        """
        IF NOT EXISTS (
            SELECT 1 FROM sys.indexes
            WHERE name = 'IX_attendance_logs_emp_id'
              AND object_id = OBJECT_ID('dbo.attendance_logs')
        )
        BEGIN
            CREATE NONCLUSTERED INDEX IX_attendance_logs_emp_id
            ON dbo.attendance_logs (emp_id, iso_time DESC);
        END
        """,
        """
        IF OBJECT_ID('dbo.attendance_snapshots', 'U') IS NULL
        BEGIN
            CREATE TABLE dbo.attendance_snapshots (
                log_id BIGINT PRIMARY KEY
                    FOREIGN KEY REFERENCES dbo.attendance_logs(id) ON DELETE CASCADE,
                photo_bytes VARBINARY(MAX) NOT NULL,
                created_at DATETIME2(0) NOT NULL DEFAULT SYSDATETIME()
            );
        END
        """,
        """
        IF OBJECT_ID('dbo.admin_users', 'U') IS NULL
        BEGIN
            CREATE TABLE dbo.admin_users (
                user_id INT IDENTITY(1,1) PRIMARY KEY,
                username NVARCHAR(100) NOT NULL UNIQUE,
                password_hash NVARCHAR(255) NOT NULL,
                role NVARCHAR(32) NOT NULL DEFAULT 'admin'
            );
        END
        """,
    ]

    with db_cursor(commit=True) as cursor:
        for statement in ddl_statements:
            cursor.execute(statement)

        cursor.execute("SELECT COUNT(*) FROM dbo.shifts")
        if int(cursor.fetchone()[0]) == 0:
            cursor.execute(
                """
                INSERT INTO dbo.shifts (shift_name, start_time, end_time, grace_minutes)
                VALUES (?, ?, ?, ?)
                """,
                ("General Shift", "09:00:00", "18:00:00", 15),
            )
            logger.info("Seeded default shift: General Shift (09:00:00-18:00:00, grace 15m).")

        cursor.execute("SELECT COUNT(*) FROM dbo.admin_users")
        if int(cursor.fetchone()[0]) == 0:
            password = settings.admin_default_password.strip()
            if not password:
                logger.error(
                    "dbo.admin_users is empty and ADMIN_DEFAULT_PASSWORD is not set; "
                    "skipping default admin seed."
                )
            else:
                cursor.execute(
                    """
                    INSERT INTO dbo.admin_users (username, password_hash, role)
                    VALUES (?, ?, ?)
                    """,
                    (settings.admin_default_user.strip() or "admin", hash_password(password), "admin"),
                )
                logger.info("Seeded default admin user: %s", settings.admin_default_user)


def check_db_connection() -> bool:
    """Return True if a lightweight SELECT 1 succeeds against MS SQL."""
    try:
        with db_cursor(commit=False) as cursor:
            cursor.execute("SELECT 1")
            cursor.fetchone()
        return True
    except Exception:
        logger.exception("MS SQL health check failed.")
        return False


def get_default_shift_id() -> int:
    """Return the lowest existing shift_id from dbo.shifts."""
    with db_cursor(commit=False) as cursor:
        cursor.execute("SELECT TOP 1 shift_id FROM dbo.shifts ORDER BY shift_id ASC")
        row = cursor.fetchone()
    if row is None:
        raise RuntimeError("No shifts exist in dbo.shifts. Run init_db() first.")
    return int(row[0])


def list_cameras(enabled_only: bool = True) -> list[dict[str, Any]]:
    """List cameras configured in dbo.cameras."""
    sql = "SELECT camera_id, label, rtsp_url, doorway, is_enabled FROM dbo.cameras"
    if enabled_only:
        sql += " WHERE is_enabled = 1"
    sql += " ORDER BY camera_id ASC"
    with db_cursor(commit=False) as cursor:
        cursor.execute(sql)
        return _rows_to_dicts(cursor)


def upsert_employee(
    emp_id: str,
    full_name: str,
    department: str = "",
    designation: str = "",
    shift_id: int | None = None,
    photo_path: str | None = None,
    is_active: bool = True,
) -> None:
    """Insert or update an employee row in dbo.employees."""
    resolved_shift_id = get_default_shift_id() if shift_id is None else int(shift_id)
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            MERGE dbo.employees AS target
            USING (SELECT ? AS emp_id) AS source
            ON target.emp_id = source.emp_id
            WHEN MATCHED THEN
                UPDATE SET
                    full_name = ?,
                    department = ?,
                    designation = ?,
                    shift_id = ?,
                    photo_path = COALESCE(?, target.photo_path),
                    is_active = ?
            WHEN NOT MATCHED THEN
                INSERT (emp_id, full_name, department, designation, shift_id, photo_path, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                emp_id,
                full_name,
                department,
                designation,
                resolved_shift_id,
                photo_path,
                1 if is_active else 0,
                emp_id,
                full_name,
                department,
                designation,
                resolved_shift_id,
                photo_path,
                1 if is_active else 0,
            ),
        )


def insert_attendance_log(
    *,
    iso_time: datetime,
    camera_id: str,
    emp_id: str,
    confidence: float,
    snapshot_key: str | None = None,
    photo_bytes: bytes | None = None,
    source: str = "CAMERA",
    edited_by: str | None = None,
    edit_reason: str | None = None,
) -> int:
    """Insert an attendance punch and optional SQL JPEG snapshot in one transaction."""
    clean_ts = iso_time.replace(microsecond=0, tzinfo=None)
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            INSERT INTO dbo.attendance_logs
                (iso_time, camera_id, emp_id, confidence, snapshot_key, source, edited_by, edit_reason)
            OUTPUT INSERTED.id
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_ts,
                camera_id,
                emp_id,
                float(confidence),
                snapshot_key,
                source,
                edited_by,
                edit_reason,
            ),
        )
        log_id = int(cursor.fetchone()[0])

        if photo_bytes is not None:
            cursor.execute(
                """
                INSERT INTO dbo.attendance_snapshots (log_id, photo_bytes)
                VALUES (?, ?)
                """,
                (log_id, pyodbc.Binary(photo_bytes)),
            )
    return log_id


def get_logged_emp_ids_for_date(day_str: str) -> set[str]:
    """Return emp_ids that already have a non-deleted log on YYYY-MM-DD."""
    start_dt = datetime.strptime(day_str, "%Y-%m-%d")
    end_dt = start_dt.replace(hour=23, minute=59, second=59)
    with db_cursor(commit=False) as cursor:
        cursor.execute(
            """
            SELECT DISTINCT emp_id
            FROM dbo.attendance_logs
            WHERE is_deleted = 0
              AND iso_time >= ?
              AND iso_time <= ?
            """,
            (start_dt, end_dt),
        )
        return {str(row[0]) for row in cursor.fetchall()}
