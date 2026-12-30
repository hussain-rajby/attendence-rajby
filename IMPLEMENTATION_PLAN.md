# CCTV Attendance System — Master Windows Implementation Plan

## 1. System Overview & Target Environment

Build a complete, production-ready **`attendance-system`** monorepo directly inside the repository root (`CCTV-attendance/`) with zero `TODO` comments, stub functions, or placeholder files.

- **Development Workflow (`agy` CLI + Two-Machine Split):** Code is implemented in phases via `agy` CLI, statically verified before each commit, committed to Git after each phase on `main`, and pulled onto the production server (`C:\attendance`) for runtime execution. Never start long-running CCTV/web servers or connect to production MS SQL from the dev machine.
- **Current Focus:** **Phase 1 only** — bare-minimum setup to get person/face detection running end-to-end. Phases 2 and 3 remain specified below and will be implemented in later sessions.
- **Production Server:** Bare-metal **Windows 10 Pro** (`HP 280 Pro G8`, `Intel Core i7-11700` 8C/16T, `Intel UHD Graphics 750`, `16 GB RAM`). No Ubuntu, Docker, or WSL.
- **Database:** Central **MS SQL Server** (`192.168.10.8:1433`, database `OMS`) via `pyodbc` + `ODBC Driver 18 for SQL Server`.
- **Runtime Data Isolation:** All mutable runtime state (`employee_db.npz`, `employees/`, `snapshots/`, `previews/`, `ov_cache/`) resolves strictly from `DATA_DIR` (`C:\attendance_data` in production, `./data` locally), outside the Git working tree so `git pull` never hits Windows file locks.
- **Tooling:** `uv` (Python `>=3.12,<3.13`) and `bun` (Next.js 15). Never use `pip` or `npm`.

```mermaid
flowchart LR
  CLI["engine/cli_enroll.py<br/>Raw Photos"] --> NPZ["DATA_DIR/employee_db.npz"]
  CLI --> AV["DATA_DIR/employees/*.jpg"]
  RTSP["RTSP Cameras (TCP)"] --> ENG["engine/main.py<br/>Daemon Frame Grabbers"]
  ENG --> DET["engine/detector.py<br/>YOLO26n OpenVINO FP16<br/>(UHD 750 -> CPU fallback)<br/>+ IoU Tracker"]
  DET --> REC["engine/recognizer.py<br/>InsightFace buffalo_l (CPU)<br/>Hot-Reload NPZ + Track Lock + Dedup"]
  ENG -. "annotated JPG (~6 FPS<br/>atomic_replace)" .-> PREV["DATA_DIR/previews/{camera_id}.jpg"]
  REC --> Q["Bounded Writer Queue (500)"]
  Q --> DB[("MS SQL Server<br/>192.168.10.8 / OMS")]
  Q --> ST["Snapshot Storage<br/>SQL / Disk / S3"]
  WEB["AttendanceWeb (Phase 3)<br/>Next.js 15 (:3000)"] -- "/api/* rewrite proxy" --> API["AttendanceAPI (Phase 2)<br/>FastAPI (127.0.0.1:8000)"]
  PREV -. "Bearer-authed MJPEG<br/>via fetch() ReadableStream" .-> API
  API --> DB
  API --> ST
  API --> NPZ
  NPZ -. "st_mtime poll (3s)" .-> REC
```

---

## 2. Repository Structure

```text
.
├── .env.example
├── .gitignore                  # already present
├── AGENTS.md                   # mandatory project rules
├── IMPLEMENTATION_PLAN.md      # this file (live checkboxes per phase)
├── pyproject.toml
├── README.md
├── data/
│   └── .gitkeep
├── shared/                     # Phase 1
│   ├── __init__.py
│   ├── config.py
│   ├── db.py
│   ├── embedder.py
│   └── storage.py
├── engine/                     # Phase 1
│   ├── __init__.py
│   ├── detector.py
│   ├── recognizer.py
│   ├── main.py
│   └── cli_enroll.py
├── backend/                    # Phase 2
│   ├── __init__.py
│   ├── app.py
│   ├── auth.py
│   └── routers/
│       ├── __init__.py
│       ├── employees.py
│       ├── logs.py
│       ├── cameras.py
│       └── reports.py
├── deploy/                     # Phase 2
│   └── windows/
│       ├── setup_windows.ps1
│       ├── install_services.ps1
│       ├── update.ps1
│       └── cleanup_snapshots.ps1
└── frontend/                   # Phase 3
    ├── package.json
    ├── tsconfig.json
    ├── next.config.ts
    ├── postcss.config.mjs
    └── src/
        ├── app/
        │   ├── layout.tsx
        │   ├── globals.css
        │   ├── page.tsx
        │   ├── login/page.tsx
        │   ├── employees/page.tsx
        │   ├── cameras/page.tsx
        │   └── reports/page.tsx
        ├── components/
        │   ├── Navbar.tsx
        │   ├── AuthImage.tsx
        │   ├── MjpegPreview.tsx
        │   ├── SnapshotModal.tsx
        │   └── TimeCorrectionModal.tsx
        └── lib/
            └── api.ts
```

---

## 3. Mandatory Technical Safeguards (`AGENTS.md`)

1. **Windows OpenVINO DLL Preload (`shared/embedder.py`):**
   - On `os.name == "nt"`, BEFORE importing `onnxruntime` or `insightface`, locate `openvino/libs` (from `openvino.__file__` or `sys.prefix / "Lib/site-packages/openvino/libs"`), register it via `os.add_dll_directory()`, prepend it to `os.environ["PATH"]`, and explicitly call `ctypes.CDLL(str(ov_libs / "openvino.dll"))` to prevent Windows `Error 126`.
   - Set InsightFace's model root to `DATA_DIR/ov_cache/insightface` (never `~` / `USERPROFILE`) so NSSM background services under `LocalSystem` or service accounts locate cached ONNX models reliably.
2. **Exact Dependency Pins (`pyproject.toml`):**
   - `numpy>=1.26.4,<2.0.0`
   - `onnxruntime-openvino==1.24.1`
   - `openvino==2025.4.1`
   - `insightface>=0.7.3` *(Windows note: compiling from sdist needs MSVC C++ Build Tools unless a prebuilt `cp312-win_amd64` wheel is installed; verify CPU `onnxruntime` / GUI `opencv-python` do not shadow `onnxruntime-openvino` / `opencv-python-headless`)*
   - `ultralytics>=8.4.0` *(minimum `>=8.3.222` required for `yolo26n.pt`)*
   - `opencv-python-headless>=4.10.0`
   - `pyodbc>=5.1.0`
   - `pydantic-settings>=2.6.0`
   - `python-dotenv>=1.0.1`
   - `passlib[bcrypt]>=1.7.4`
   - `bcrypt>=4.0.0,<4.1.0` *(prevents `AttributeError: module 'bcrypt' has no attribute '__about__'`)*
   - `boto3>=1.35.0`
   - Added in Phase 2: `fastapi>=0.115.0`, `uvicorn[standard]>=0.32.0`, `python-multipart>=0.0.12`, `PyJWT>=2.9.0`.
3. **RTSP Over TCP (`engine/main.py`):**
   - Set `os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|max_delay;500000"` **before** `import cv2` so FFmpeg never falls back to lossy UDP or buffers stale frames.
4. **Live MJPEG Preview (`engine/main.py`, `backend/routers/cameras.py`, `frontend/`):**
   - Keep `opencv-python-headless`. `engine/main.py` writes throttled (~6 FPS) annotated JPEGs atomically (`atomic_replace`) to `DATA_DIR/previews/{camera_id}.jpg` when `ENABLE_LIVE_PREVIEW=true`.
   - `GET /api/cameras/{camera_id}/live` streams `multipart/x-mixed-replace; boundary=frame` with `Cache-Control: no-cache, no-store` and `X-Accel-Buffering: no`.
   - `GET /api/cameras/{camera_id}/preview.jpg` provides a single-frame fallback in case a reverse proxy buffers chunked MJPEG streams.
5. **Windows Atomic File Replacement (`shared/storage.py`, `shared/embedder.py`):**
   - Implement `atomic_replace(src, dst, retries=5, delay=0.02)` retrying `os.replace` on `PermissionError` (`WinError 5/32`), cleaning up `src` on final failure.
   - Use unique temp NPZ filenames (`employee_db.<pid>.<tid>.tmp.npz` — must end in `.npz` so `np.savez` does not append `.npz`).
6. **Employee ID & Path Sanitization (`shared/embedder.py`, `engine/cli_enroll.py`, `backend/routers/employees.py`):**
   - `sanitize_emp_id(raw_id)` trims whitespace, repeatedly strips trailing `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp` (case-insensitive), rejects empty / `.` / `..` / path separators / >64 chars.
   - `sanitize_safe_id(raw_id, label)` protects `camera_id` preview paths against traversal.
7. **Thread-Safe `pyodbc` Connections (`shared/db.py`):**
   - Never share a global `pyodbc.Connection` across threads. Use `@contextmanager def db_cursor(commit=False)` with short-lived connections (`Encrypt=yes;TrustServerCertificate=yes;Connection Timeout=10;`).
   - Normalize `DATETIME2(0)` to naive local ISO-8601 (`YYYY-MM-DDTHH:MM:SS`, no `Z` suffix) and `TIME(0)` to `"HH:MM:SS"`.
8. **Frontend Media Auth (`frontend/` — Strict `AGENTS.md` #7):**
   - **Never put JWTs or preview tokens in query strings.**
   - Static avatars (`GET /api/employees/{emp_id}/photo`) and snapshots (`GET /api/logs/{log_id}/snapshot`) use authenticated `fetch()` converted to Blob URLs, revoked on unmount.
   - Live MJPEG previews (`GET /api/cameras/{camera_id}/live`) require standard `Authorization: Bearer <jwt>` and are consumed via authenticated `fetch()` + `AbortController` + `ReadableStream` multipart boundary parser (with single-frame `GET /api/cameras/{camera_id}/preview.jpg` polling fallback), revoking each previous frame's Blob URL on replacement and on unmount.

---

## 4. MS SQL Server Schema (`OMS`)

`shared/db.py:init_db()` runs idempotent T-SQL (`IF OBJECT_ID(...) IS NULL`):

- **`dbo.shifts`**: `shift_id INT IDENTITY(1,1) PRIMARY KEY`, `shift_name NVARCHAR(100) NOT NULL UNIQUE`, `start_time TIME(0) NOT NULL`, `end_time TIME(0) NOT NULL`, `grace_minutes INT NOT NULL DEFAULT 15` (seeds `'General Shift'`, `'09:00:00'`, `'18:00:00'`, `15` if empty).
- **`dbo.employees`**: `emp_id NVARCHAR(64) PRIMARY KEY`, `full_name NVARCHAR(150) NOT NULL`, `department NVARCHAR(100) NOT NULL DEFAULT ''`, `designation NVARCHAR(100) NOT NULL DEFAULT ''`, `shift_id INT NOT NULL FOREIGN KEY REFERENCES dbo.shifts(shift_id)`, `photo_path NVARCHAR(500) NULL`, `is_active BIT NOT NULL DEFAULT 1`, `created_at DATETIME2(0) NOT NULL DEFAULT SYSDATETIME()`.
- **`dbo.cameras`**: `camera_id NVARCHAR(64) PRIMARY KEY`, `label NVARCHAR(150) NOT NULL`, `rtsp_url NVARCHAR(500) NOT NULL`, `doorway NVARCHAR(50) NOT NULL DEFAULT 'BOTH'`, `is_enabled BIT NOT NULL DEFAULT 1`.
- **`dbo.attendance_logs`**: `id BIGINT IDENTITY(1,1) PRIMARY KEY`, `iso_time DATETIME2(0) NOT NULL`, `camera_id NVARCHAR(64) NOT NULL`, `emp_id NVARCHAR(64) NOT NULL`, `confidence FLOAT NOT NULL`, `snapshot_key NVARCHAR(500) NULL`, `original_time DATETIME2(0) NULL`, `source NVARCHAR(32) NOT NULL DEFAULT 'CAMERA'`, `is_deleted BIT NOT NULL DEFAULT 0`, `edited_by NVARCHAR(100) NULL`, `edit_reason NVARCHAR(500) NULL`.
  - Indexes: `IX_attendance_logs_iso_time` on `(iso_time DESC)` and `IX_attendance_logs_emp_id` on `(emp_id, iso_time DESC)`.
- **`dbo.attendance_snapshots`**: `log_id BIGINT PRIMARY KEY FOREIGN KEY REFERENCES dbo.attendance_logs(id) ON DELETE CASCADE`, `photo_bytes VARBINARY(MAX) NOT NULL`, `created_at DATETIME2(0) NOT NULL DEFAULT SYSDATETIME()`.
- **`dbo.admin_users`**: `user_id INT IDENTITY(1,1) PRIMARY KEY`, `username NVARCHAR(100) NOT NULL UNIQUE`, `password_hash NVARCHAR(255) NOT NULL`, `role NVARCHAR(32) NOT NULL DEFAULT 'admin'` (seeds `ADMIN_DEFAULT_USER` only if `ADMIN_DEFAULT_PASSWORD` is non-empty; logs an explicit error otherwise instead of creating a blank/weak password).

---

## 5. FastAPI Endpoint Contract (Phase 2)

- **Health & Auth:**
  - `GET /api/health` (public) → `{"status": "ok", "db": "connected"|"error", "storage": str, "enrolled_count": int}`
  - `POST /api/auth/login` (public) → `{"access_token": str, "token_type": "bearer", "username": str, "role": str}`
  - `GET /api/auth/me` (auth) → `{"username": str, "role": str}`
- **Employees & Shifts (`routers/employees.py`):**
  - `GET /api/employees?search=&include_inactive=false`
  - `POST /api/employees` (multipart: `emp_id`, `full_name`, `department`, `designation`, `shift_id`, `photo`)
  - `PATCH /api/employees/{emp_id}` (update metadata + optional photo re-enrollment)
  - `PATCH /api/employees/{emp_id}/toggle`
  - `GET /api/employees/{emp_id}/photo` (streams `image/jpeg`, auth required)
  - `GET /api/employees/shifts` & `POST /api/employees/shifts`
- **Attendance Logs (`routers/logs.py`):**
  - `GET /api/logs?page=1&page_size=25&date=&emp_id=&camera_id=&include_deleted=false`
  - `GET /api/logs/{log_id}/snapshot` (streams `image/jpeg`, auth required)
  - `PATCH /api/logs/{log_id}` (`{"iso_time": str, "edit_reason": str}` — preserves `original_time`, sets `source='MANUAL_EDIT'`, `edited_by`)
  - `DELETE /api/logs/{log_id}?reason=` (soft-delete)
  - `POST /api/logs/manual` (`source='MANUAL'`)
- **Cameras (`routers/cameras.py`):**
  - `GET /api/cameras`, `POST /api/cameras`, `PATCH /api/cameras/{camera_id}`, `DELETE /api/cameras/{camera_id}`
  - `GET /api/cameras/{camera_id}/live` (Bearer JWT auth, MJPEG stream — **no `?pt=` query token**)
  - `GET /api/cameras/{camera_id}/preview.jpg` (Bearer JWT auth, single JPEG fallback)
- **Reports (`routers/reports.py`):**
  - `GET /api/reports/daily?date=YYYY-MM-DD&department=` (includes `Absent` employees, `On-Time` | `Late` | `Absent`)
  - `GET /api/reports/export.csv?date=YYYY-MM-DD&department=` (RFC-4180 CSV download)

---

## 6. Phased Implementation Checklist

### Phase 1: Bare-Minimum Prototype — Shared Core & CCTV Detection Engine *(ACTIVE)*

- [ ] `pyproject.toml` — Python `>=3.12,<3.13`, hatchling packages `["shared", "engine"]`, exact pins (`onnxruntime-openvino==1.24.1`, `openvino==2025.4.1`, `ultralytics>=8.4.0`, `bcrypt>=4.0.0,<4.1.0`, `passlib[bcrypt]>=1.7.4`, etc.).
- [ ] `.env.example` — hardware-matched defaults (`MSSQL_HOST=192.168.10.8`, `MSSQL_DATABASE=OMS`, `DATA_DIR=./data`, `YOLO_MODEL=yolo26n.pt`, `YOLO_IMGSZ=480`, `YOLO_DEVICE=GPU`, `FACE_DEVICE=CPU`, `SIMILARITY_THRESHOLD=0.42`, `MIN_FACE_SIZE=60`, `TARGET_FPS=8`, `PREVIEW_FPS=6`, `ENABLE_LIVE_PREVIEW=true`, `DEDUP_MODE=cooldown`, `EVENT_DEDUP_SEC=30`, `SNAPSHOT_STORAGE=sql`, `RTSP_URLS=`).
- [ ] `data/.gitkeep` & `README.md` — concise Phase 1 setup, `--no-db` / `--dry-run` smoke-test commands, and two-machine Git workflow.
- [ ] `shared/__init__.py` — package version marker.
- [ ] `shared/config.py` — `pydantic-settings` `Settings` resolving `.env` from CWD or repo root; `DATA_DIR` path properties (`employees`, `snapshots`, `previews`, `ov_cache`, `ov_cache/insightface`, `employee_db.npz`) and `ensure_data_dirs()`.
- [ ] `shared/db.py` — `detect_odbc_driver()`, thread-safe `db_cursor()`, idempotent `init_db()` (full OMS schema), and minimal Phase 1 helpers (`list_cameras`, `upsert_employee`, `insert_attendance_log`, `get_logged_emp_ids_for_date`).
- [ ] `shared/embedder.py` — Windows `ctypes.CDLL` OpenVINO DLL preload before `onnxruntime`, `sanitize_emp_id()`, `sanitize_safe_id()`, `FaceEmbedder` (`buffalo_l` + CLAHE + quality check + L2 norm), and thread-safe atomic `.npz` store (`employee_db.<pid>.<tid>.tmp.npz` → `atomic_replace`).
- [ ] `shared/storage.py` — `atomic_replace()` (retrying `WinError 5/32`), JPEG resize/encode helpers (`256px` Q80 avatars, `160px` Q75 snapshots), `write_preview_frame()` (`DATA_DIR/previews/{camera_id}.jpg`), and `sql` / `disk` / `s3` snapshot storage.
- [ ] `engine/__init__.py` — package marker.
- [ ] `engine/detector.py` — `ensure_openvino_model()` (caches FP16 IR under `DATA_DIR/ov_cache/`), `IoUTracker`, and `PersonDetector` (`GPU` with automatic `CPU` fallback).
- [ ] `engine/recognizer.py` — `FaceRecognizer` with 3s `st_mtime` NPZ hot-reload, positive-match track lock + `0.5s` retry backoff on blurry/small faces, cosine similarity matching, and `cooldown` / `daily` deduplication.
- [ ] `engine/main.py` — sets `OPENCV_FFMPEG_CAPTURE_OPTIONS` TCP flags before `import cv2`, supports `--dry-run` (skips SQL, reads `RTSP_URLS`, prints matches, writes preview JPEGs), runs per-camera daemon threads with reconnect backoff (`1s → 30s`), crops padded upper 60% person ROI, writes throttled `PREVIEW_FPS` annotated previews, drains bounded writer queue (`maxsize=500`), handles `SIGINT`/`SIGTERM`.
- [ ] `engine/cli_enroll.py` — batch CLI enrollment (`--input`, `--department`, `--designation`, `--shift-id`, `--no-db`) supporting flat `<emp_id>.<ext>` files and nested `<emp_id>/*` folders with `sanitize_emp_id()` and summary report.
- [ ] **Phase 1 Gate & Git Commit:** `py_compile` all Python files, verify import-order guards, commit to `main` (`feat(phase1): add shared core and CCTV detection engine prototype`).

### Phase 2: FastAPI Backend & Native Windows Deployment *(DEFERRED)*

- [ ] Expand `pyproject.toml` (`packages = ["shared", "engine", "backend"]` + `fastapi`, `uvicorn[standard]`, `python-multipart`, `PyJWT`).
- [ ] Expand `shared/db.py` with full CRUD, pagination, edit/soft-delete, and daily report helpers.
- [ ] `backend/__init__.py` & `backend/routers/__init__.py`.
- [ ] `backend/auth.py` — `passlib` (`bcrypt<4.1.0`), `PyJWT` (`HS256`), `get_current_user`, `POST /api/auth/login`, `GET /api/auth/me`.
- [ ] `backend/app.py` — FastAPI app with `lifespan` `init_db()`, CORS, router mounting, `GET /api/health`.
- [ ] `backend/routers/employees.py` — CRUD, photo upload/validation/NPZ update, photo streaming, shifts.
- [ ] `backend/routers/logs.py` — paginated logs, snapshot streaming, audited time correction, soft delete, manual punch.
- [ ] `backend/routers/cameras.py` — CRUD, Bearer-authed MJPEG `/live` and single-frame `/preview.jpg`.
- [ ] `backend/routers/reports.py` — daily First-In / Last-Out summary and RFC-4180 CSV export.
- [ ] `deploy/windows/setup_windows.ps1`, `install_services.ps1` (3 NSSM services + optional `-ServiceUser`/`-ServicePassword` for UHD 750 Session-0 GPU + firewall rule for `:3000`), `update.ps1`, `cleanup_snapshots.ps1` (regex guard for `YYYY-MM-DD` folders > 60 days).
- [ ] **Phase 2 Gate & Git Commit:** `py_compile`, commit to `main` (`feat(phase2): add FastAPI backend and Windows NSSM deployment`).

### Phase 3: Next.js 15 Admin Frontend *(DEFERRED)*

- [ ] `frontend/package.json`, `tsconfig.json`, `next.config.ts` (`/api/:path*` rewrite → `127.0.0.1:8000`), `postcss.config.mjs` (`@tailwindcss/postcss`).
- [ ] `frontend/src/app/layout.tsx` & `globals.css` (`#09090b` background, `#18181b` surfaces, `#27272a` borders, `@import "tailwindcss";`).
- [ ] `frontend/src/lib/api.ts` — typed models, `localStorage` JWT helpers, `apiFetch` with `401` redirect, `fetchAuthorizedBlobUrl`, `downloadAuthorizedFile`.
- [ ] `frontend/src/components/Navbar.tsx`, `AuthImage.tsx`, `MjpegPreview.tsx` (`fetch()` + `ReadableStream` MJPEG parser + `/preview.jpg` fallback, zero URL tokens), `SnapshotModal.tsx`, `TimeCorrectionModal.tsx`.
- [ ] `frontend/src/app/login/page.tsx`, `page.tsx` (Logs), `employees/page.tsx`, `cameras/page.tsx`, `reports/page.tsx`.
- [ ] **Phase 3 Gate & Git Commit:** `cd frontend && bun install && bunx tsc --noEmit && bun run build`, commit to `main` (`feat(phase3): add Next.js 15 admin dashboard`).

---

## 7. Verification & Rollout Gates

### Dev Machine Static Checks (Before Each Phase Commit)
- **WSL / Linux shell:**
  ```bash
  python3 -m py_compile shared/*.py engine/*.py
  ```
- **Windows PowerShell (`AGENTS.md` standard):**
  ```powershell
  uv sync
  .\.venv\Scripts\python.exe -m py_compile shared\__init__.py shared\config.py shared\db.py shared\embedder.py shared\storage.py engine\__init__.py engine\detector.py engine\recognizer.py engine\main.py engine\cli_enroll.py
  ```
- Confirm import-order guards (`_preload_openvino_dlls()` before `onnxruntime`, `OPENCV_FFMPEG_CAPTURE_OPTIONS` before `cv2`), zero `TODO`/`FIXME` placeholders, and clean `git status`.

### Production Server Smoke Test (`HP 280 Pro G8` — Windows 10 Pro)
1. Pull `main` to `C:\attendance`, run `uv sync`, verify neither CPU `onnxruntime` nor GUI `opencv-python` shadowed `onnxruntime-openvino==1.24.1` / `opencv-python-headless`.
2. Copy `.env.example` → `.env`, set `DATA_DIR=C:\attendance_data`, `RTSP_URLS=rtsp://...`.
3. Phase 1 offline prototype smoke test:
   ```powershell
   uv run python -m engine.cli_enroll --input .\raw_photos --no-db
   uv run python -m engine.main --dry-run
   ```
   Confirm `C:\attendance_data\employee_db.npz` and annotated `C:\attendance_data\previews\cam_01.jpg` update with bounding boxes and matched IDs.
4. Configure `MSSQL_PASSWORD`, verify OpenVINO UHD 750 devices & MS SQL `OMS` connectivity:
   ```powershell
   uv run python -c "import shared.embedder, openvino as ov; from shared.db import init_db; init_db(); print('Devices:', ov.Core().available_devices); print('OMS: OK')"
   ```
5. Run `engine.cli_enroll` and `engine.main` without `--dry-run` / `--no-db` to confirm writes to `OMS`.
