# Attendance System Monorepo — Implementation Plan

## Goal Description

Build a complete, production-ready **`attendance-system`** monorepo in the current workspace (`C:\Users\bilal.iqbal\Desktop\hussain\programming\CCTV-attendance`) with zero `TODO` comments, stub functions, or placeholder files.

The system integrates:
- **`shared/`** — Settings (`pydantic-settings`), MS SQL Server ODBC data layer (`pyodbc`), InsightFace + OpenVINO face embedder (`buffalo_l`), and multi-backend JPEG snapshot storage (`sql` / `disk` / `s3`).
- **`engine/`** — Real-time multi-camera CCTV worker using YOLO OpenVINO FP16 person detection (`GPU` with `CPU` fallback), IoU tracking, hot-reloaded face embeddings, restart-safe `cooldown`/`daily` deduplication, async SQL/disk I/O writer queue, and CLI batch enrollment.
- **`backend/`** — FastAPI REST API with JWT authentication, employee enrollment & photo streaming, paginated attendance logs with snapshot viewing and audited time corrections/soft deletes, camera CRUD, and daily shift First-In / Last-Out reports with CSV export.
- **`frontend/`** — Next.js 15 (App Router) + TypeScript + Tailwind CSS v4 dark-themed minimalist admin UI (`#09090b` background, `#18181b` cards, `#27272a` borders) managed with `bun`.
- **`deploy/`** — Ubuntu 24.04 LTS provisioning script (Intel UHD 630 OpenCL/Level Zero, `msodbcsql18`, `nginx`, `uv`, `bun`), systemd units, Nginx reverse proxy config, and 60-day snapshot cleanup script.

```mermaid
flowchart LR
  RTSP["RTSP Cameras"] --> ENG["engine/main.py<br/>Frame Grabbers"]
  ENG --> DET["engine/detector.py<br/>YOLO OpenVINO FP16 + IoU Tracker"]
  DET --> REC["engine/recognizer.py<br/>InsightFace buffalo_l (CPU)<br/>Hot-Reload NPZ + Dedup"]
  REC --> Q["Background Writer Queue"]
  Q --> DB[("MS SQL Server<br/>OMS")]
  Q --> ST["Storage<br/>SQL / Disk / S3"]
  WEB["frontend/<br/>Next.js 15 (:3000)"] --> NGX["Nginx Reverse Proxy"]
  NGX --> API["backend/app.py<br/>FastAPI (:8000)"]
  NGX --> WEB
  NGX --> MEDIA["/opt/attendance/data/"]
  API --> DB
  API --> ST
  API --> NPZ["data/employee_db.npz"]
  NPZ -. "mtime poll (3s)" .-> REC
```

---

## User Review Required

> [!IMPORTANT]
> **Target Directory:** Files will be created directly inside the current workspace (`CCTV-attendance/`) matching the exact tree below (no extra nested `attendance-system/` folder unless requested).

> [!WARNING]
> **Dependency Compatibility Notes:**
> - `passlib[bcrypt]>=1.7.4` has a known incompatibility with `bcrypt>=4.1` (`AttributeError: module 'bcrypt' has no attribute '__about__'`). `pyproject.toml` will include the requested `passlib[bcrypt]>=1.7.4` alongside `bcrypt>=4.0.0,<4.1.0` so password hashing works cleanly on Python 3.12.
> - `onnxruntime-openvino==1.24.1` and `openvino==2025.4.1` will be pinned exactly as requested. During verification (`uv sync`), we will report any platform-specific wheel resolution issue on Windows if encountered.
> - `RTSP_URLS` (comma-separated) and optional S3/SeaweedFS vars (`S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_REGION`) will be added to `shared/config.py` and `.env.example` so fallback cameras and `SNAPSHOT_STORAGE=s3` work out of the box.

> [!NOTE]
> **Tailwind CSS v4 & Exact File Tree:**
> Because the required tree contains `postcss.config.mjs` without `tailwind.config.ts`, `frontend/` will use **Tailwind CSS v4** (`tailwindcss@^4`, `@tailwindcss/postcss`) with `@import "tailwindcss";` and custom theme tokens inside `src/app/globals.css`.

> [!NOTE]
> **Authenticated Media Loading:**
> All `/api/*` routes (except `POST /api/auth/login` and `GET /api/health`) require a JWT Bearer token. Because `<img>` elements cannot attach `Authorization` headers, the frontend will fetch avatars and snapshots via authenticated `fetch()` calls converted to object URLs (with cleanup on unmount) rather than passing JWTs in URL query strings.

---

## Open Questions

1. **Systemd service topology (`deploy/systemd/`):** The exact tree lists two units: `attendance-engine.service` and `attendance-web.service`, while `nginx/attendance.conf` proxies `/api/` to FastAPI (`127.0.0.1:8000`) and `/` to Next.js (`127.0.0.1:3000`). Would you like:
   - **(Default / Exact tree)** Keep strictly the two unit files, where `attendance-web.service` starts both `uvicorn` (`:8000`) and `bun run start` (`:3000`) via a clean signal-forwarding shell command, **or**
   - Add a third unit `attendance-api.service` so FastAPI and Next.js restart independently under systemd?
2. **Backend target Python version / workspace location:** Confirm creating files directly in `CCTV-attendance/` (recommended) rather than `CCTV-attendance/attendance-system/`.
3. **Shift management API:** Should `dbo.shifts` expose read/create endpoints on `/api/reports/shifts` (or keep it seeded with General Shift `09:00:00–18:00:00` plus an employee `shift_id` selector)? Default plan: include `GET /api/shifts` (inside `routers/employees.py` or `routers/reports.py`) so the employee enrollment form can pick shifts cleanly without adding extra router files.

---

## Proposed Changes

Exact repository layout to create:

```text
.
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
├── shared/
│   ├── __init__.py
│   ├── config.py
│   ├── db.py
│   ├── embedder.py
│   └── storage.py
├── engine/
│   ├── __init__.py
│   ├── main.py
│   ├── detector.py
│   ├── recognizer.py
│   └── cli_enroll.py
├── backend/
│   ├── __init__.py
│   ├── app.py
│   ├── auth.py
│   └── routers/
│       ├── __init__.py
│       ├── employees.py
│       ├── logs.py
│       ├── cameras.py
│       └── reports.py
├── frontend/
│   ├── package.json
│   ├── tsconfig.json
│   ├── next.config.ts
│   ├── postcss.config.mjs
│   └── src/
│       ├── app/
│       │   ├── layout.tsx
│       │   ├── globals.css
│       │   ├── page.tsx
│       │   ├── login/page.tsx
│       │   ├── employees/page.tsx
│       │   ├── cameras/page.tsx
│       │   └── reports/page.tsx
│       ├── components/
│       │   ├── Navbar.tsx
│       │   ├── SnapshotModal.tsx
│       │   └── TimeCorrectionModal.tsx
│       └── lib/
│           └── api.ts
├── deploy/
│   ├── systemd/
│   │   ├── attendance-engine.service
│   │   └── attendance-web.service
│   ├── nginx/
│   │   └── attendance.conf
│   └── scripts/
│       ├── setup_ubuntu.sh
│       └── cleanup_snapshots.sh
└── data/
    └── .gitkeep
```

---

### 1. Root Configuration & Tooling

#### [NEW] `pyproject.toml`
- Python `>=3.12,<3.13`, hatchling/setuptools package discovery for `shared`, `engine`, `backend` so `uv sync` / `uv pip install -e .` and `python -m engine.cli_enroll` work cleanly.
- Exact pinned dependencies from requirements (`numpy>=1.26.4,<2.0.0`, `onnxruntime-openvino==1.24.1`, `openvino==2025.4.1`, `insightface>=0.7.3`, `ultralytics>=8.3.0`, `opencv-python-headless>=4.10.0`, `pyodbc>=5.1.0`, `fastapi>=0.115.0`, `uvicorn[standard]>=0.32.0`, `python-multipart>=0.0.12`, `pydantic-settings>=2.6.0`, `python-dotenv>=1.0.1`, `PyJWT>=2.9.0`, `passlib[bcrypt]>=1.7.4`, `bcrypt>=4.0.0,<4.1.0`, `boto3>=1.35.0`).

#### [NEW] `.env.example`, `.gitignore`, `README.md`, `data/.gitkeep`
- `.env.example`: All config vars with safe defaults and placeholder secrets.
- `.gitignore`: `.env`, `.venv/`, `__pycache__/`, `data/*` (except `data/.gitkeep`), `*.npz`, `*_openvino_model/`, `*.pt`, `node_modules/`, `.next/`, `bun.lockb` optional note.
- `README.md`: Architecture summary, quick start (Windows dev + Ubuntu 24.04 prod), `.env` initialization, CLI enrollment usage, and systemd/Nginx setup.

---

### 2. Shared Core Library (`shared/`)

#### [NEW] `shared/__init__.py`
Package marker exporting version constant.

#### [NEW] `shared/config.py`
- `Settings(BaseSettings)` loading from `.env` (`extra="ignore"`, `case_sensitive=False`):
  - DB: `MSSQL_HOST` (`192.168.10.8`), `MSSQL_PORT` (`1433`), `MSSQL_USER` (`sa`), `MSSQL_PASSWORD`, `MSSQL_DATABASE` (`OMS`)
  - Paths: `DATA_DIR` (`./data`) with resolved helper properties (`employees_dir`, `snapshots_dir`, `ov_cache_dir`, `embeddings_path`)
  - Inference: `YOLO_MODEL` (`yolo26n.pt`), `YOLO_IMGSZ` (`480`), `YOLO_DEVICE` (`GPU`), `YOLO_CONF` (`0.35`), `FACE_DEVICE` (`CPU`), `SIMILARITY_THRESHOLD` (`0.42`), `MIN_FACE_SIZE` (`60`), `TARGET_FPS` (`6`)
  - Dedup: `DEDUP_MODE` (`cooldown` | `daily`), `EVENT_DEDUP_SEC` (`30`)
  - Storage: `SNAPSHOT_STORAGE` (`sql` | `disk` | `s3`), optional S3 settings (`S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_REGION`)
  - Auth & Fallback: `JWT_SECRET`, `JWT_EXPIRE_HOURS` (`24`), `ADMIN_DEFAULT_USER` (`admin`), `ADMIN_DEFAULT_PASSWORD`, `RTSP_URLS` (`""`), `CORS_ORIGINS` (`"http://localhost:3000,http://127.0.0.1:3000"`).
- Cached `get_settings()` singleton via `@lru_cache`.

#### [NEW] `shared/db.py`
- `detect_odbc_driver()` scanning `pyodbc.drivers()` prioritizing `ODBC Driver 18 for SQL Server`, then `ODBC Driver 17 for SQL Server`, raising a clear error if neither is installed.
- `get_conn()` returning a `pyodbc.Connection` with `Encrypt=yes;TrustServerCertificate=yes;Connection Timeout=10;` and `autocommit=False`.
- `init_db()` executing idempotent T-SQL (`IF OBJECT_ID(...) IS NULL`):
  - `dbo.shifts` (`shift_id`, `shift_name`, `start_time`, `end_time`, `grace_minutes`) — seeds `General Shift` (`09:00:00`–`18:00:00`, grace `15`) if empty.
  - `dbo.employees` (`emp_id`, `full_name`, `department`, `designation`, `shift_id`, `photo_path`, `is_active`, `created_at`).
  - `dbo.cameras` (`camera_id`, `label`, `rtsp_url`, `doorway`, `is_enabled`).
  - `dbo.attendance_logs` (`id`, `iso_time`, `camera_id`, `emp_id`, `confidence`, `snapshot_key`, `original_time`, `source`, `is_deleted`, `edited_by`, `edit_reason`) + non-clustered indexes `IX_attendance_logs_iso_time` and `IX_attendance_logs_emp_id`.
  - `dbo.attendance_snapshots` (`log_id`, `photo_bytes VARBINARY(MAX)`, `created_at`).
  - `dbo.admin_users` (`user_id`, `username UNIQUE`, `password_hash`, `role`) — seeds default admin user hashed with `passlib` bcrypt if empty.
- Query helpers (all parameterized with `?`):
  - Auth: `get_admin_user(username)`
  - Attendance writes/reads: `insert_attendance_log(...)` using `OUTPUT INSERTED.id` + optional `pyodbc.Binary` insert into `dbo.attendance_snapshots` in the same transaction; `get_logged_emp_ids_for_date(day_str)`; `list_attendance_logs(...)` (paginated, joined with `dbo.employees` & `dbo.cameras`); `get_snapshot_info(log_id)`; `update_attendance_log_time(...)` (preserves `original_time` via `COALESCE(original_time, iso_time)`, sets `source='MANUAL_EDIT'`, `edited_by`, `edit_reason`); `soft_delete_attendance_log(...)` (`is_deleted=1`, `edited_by`, `edit_reason`).
  - Employees: `list_employees()`, `get_employee(emp_id)`, `upsert_employee(...)`, `set_employee_active(emp_id, is_active)`, `list_shifts()`.
  - Cameras: `list_cameras(enabled_only=False)`, `get_camera(camera_id)`, `upsert_camera(...)`, `update_camera(...)`, `delete_camera(camera_id)`.
  - Reports: `get_daily_summary(day_str)` computing `First-In` (`MIN(iso_time)`), `Last-Out` (`MAX(iso_time)`), `punch_count`, duration minutes, shift start/end/grace, and `Late`/`On-Time`/`Absent` status in T-SQL/Python cleanly.

#### [NEW] `shared/embedder.py`
- Cross-platform DLL guard at module top: on `os.name == "nt"`, registers `openvino/libs` via `os.add_dll_directory()` (searching site-packages & `openvino.__file__`) before importing `onnxruntime`.
- Configures `onnxruntime.SessionOptions` with `graph_optimization_level = ORT_DISABLE_ALL`, OpenVINO provider options `device_type = settings.FACE_DEVICE` (`CPU`) and `cache_dir = str(settings.ov_cache_dir)`.
- `FaceEmbedder`: lazy/singleton loader for InsightFace `buffalo_l` (`FaceAnalysis`), ensuring `ov_cache` directory exists, applying CLAHE (`clipLimit=2.0, tileGridSize=(8,8)`) on the L channel (LAB color space) of cropped faces before inference/alignment, extracting L2-normalized 512-d `float32` vectors (`norm > 0`), and supporting both full-image enrollment (picks largest face above quality check) and pre-cropped CCTV face/person ROI extraction.
- Atomic embedding store:
  - `save_embeddings_db(db_path, embeddings_dict)` — writes temp `.npz` in the same directory using `np.savez` and atomically replaces via `os.replace`.
  - `load_embeddings_db(db_path)` — returns `(emp_ids: list[str], matrix: np.ndarray [N, 512] float32)` safely handling missing/empty DB.
  - `upsert_employee_embedding(db_path, emp_id, embedding)` & `remove_employee_embedding(db_path, emp_id)` thread-safe helpers using a process-level lock.

#### [NEW] `shared/storage.py`
- OpenCV JPEG encoder helpers:
  - `resize_and_encode_jpeg(image_bgr, max_size, quality) -> bytes` (maintains aspect ratio, never upscales unnecessarily).
  - `save_enrollment_photo(emp_id, image_bgr) -> str`: compresses (`max_size=256`, JPEG quality `80`) to `DATA_DIR/employees/<emp_id>.jpg` atomically.
  - `load_enrollment_photo(emp_id) -> bytes | None`.
  - `save_snapshot(face_crop_bgr, ts) -> tuple[str | None, bytes | None]`: compresses (`max_size=160`, JPEG quality `75`), then:
    - `sql`: returns `(None, jpeg_bytes)` for `dbo.attendance_snapshots`.
    - `disk`: writes `DATA_DIR/snapshots/YYYY-MM-DD/<uuid>.jpg`, returns `(relative_key, None)`.
    - `s3`: uploads via `boto3` client (using `S3_ENDPOINT_URL`, bucket, credentials) to `snapshots/YYYY-MM-DD/<uuid>.jpg`, returns `(object_key, None)`.
  - `load_snapshot(log_id, snapshot_key) -> bytes | None`: reads from SQL (`dbo.attendance_snapshots`), disk (with path traversal guard), or S3 according to key/storage mode.

---

### 3. Real-Time Vision Engine (`engine/`)

#### [NEW] `engine/__init__.py`
Package marker.

#### [NEW] `engine/detector.py`
- `ensure_openvino_model(model_path, imgsz)`: checks for `<stem>_openvino_model/` directory; if absent, loads `ultralytics.YOLO(model_path)` and exports with `format="openvino", half=True, imgsz=imgsz`.
- `IoUTracker`: per-camera lightweight tracker assigning persistent integer `track_id`s by greedy IoU matching (`iou_threshold=0.3`, `max_age=1.5s`), expiring stale tracks automatically.
- `PersonDetector`: loads exported OpenVINO model on `YOLO_DEVICE` (`GPU` with automatic fallback to `CPU` on any OpenVINO/runtime failure, logging clearly). Filters COCO class `0` (`person`), returns list of tracked detections `(track_id, x1, y1, x2, y2, conf)`.

#### [NEW] `engine/recognizer.py`
- `FaceRecognizer`:
  - Checks `employee_db.npz` `st_mtime` every `3.0` seconds; hot-reloads normalized matrix `(N, 512)` and `emp_ids` atomically under a lock without interrupting frame capture.
  - `seed_daily_dedup(emp_ids, date_str)`: pre-populates `(emp_id, YYYY-MM-DD)` set from MS SQL on startup.
  - Track locking: `locked_tracks: dict[tuple[str, int], float]` — once a `(cam_id, track_id)` is recognized, skips re-embedding that walk-by track; prunes expired track locks periodically.
  - Matching: extracts L2-normalized embedding from padded crop via `FaceEmbedder`, checks face bbox width/height `>= MIN_FACE_SIZE`, computes vectorized cosine similarity `matrix @ embedding`, accepts match if `best_score >= SIMILARITY_THRESHOLD`.
  - Deduplication: enforces `cooldown` (`EVENT_DEDUP_SEC` per `emp_id`) or `daily` (`(emp_id, YYYY-MM-DD)` once per calendar day).

#### [NEW] `engine/main.py`
- Initializes DB (`init_db()`), seeds daily dedup set when `DEDUP_MODE=daily`, loads enabled cameras from `dbo.cameras` (falling back to comma-separated `RTSP_URLS` env var if empty).
- Spawns one daemon `CameraWorker` thread per camera with automatic RTSP reconnect backoff (`1s -> 30s`), keeping only the latest frame (preventing buffer lag) and throttling processing to `TARGET_FPS`.
- Runs `PersonDetector` + crops upper/full person ROI with 25% padding -> passes to `FaceRecognizer`; on recognition event, pushes `(camera_id, emp_id, score, ts, face_crop)` into a bounded `queue.Queue(maxsize=500)`.
- Dedicated writer thread consumes the queue, calls `save_snapshot()` + `insert_attendance_log()`, ensuring DB/disk/S3 latency never blocks inference.
- Clean shutdown on `SIGINT`/`SIGTERM`: sets stop event, joins workers, drains remaining queued events with a short timeout.

#### [NEW] `engine/cli_enroll.py`
- `python -m engine.cli_enroll --input ./raw_photos [--department ...] [--shift-id 1]`
- Supports both:
  - Flat files `<emp_id>.jpg|jpeg|png|webp` (uses filename stem as `emp_id` and humanized name)
  - Nested folders `<input>/<emp_id>/*.jpg` (averages & re-normalizes embeddings across multiple photos of the same employee).
- Saves compressed avatar via `shared.storage.save_enrollment_photo`, upserts row in `dbo.employees`, updates `employee_db.npz` atomically, and prints a summary report of enrolled/skipped/failed items.

---

### 4. FastAPI Backend (`backend/`)

#### [NEW] `backend/__init__.py` & `backend/routers/__init__.py`
Package markers.

#### [NEW] `backend/auth.py`
- `hash_password()` / `verify_password()` using `passlib.context.CryptContext(schemes=["bcrypt"], deprecated="auto")`.
- `create_access_token(username, role)` using `PyJWT` (`HS256`, `JWT_SECRET`, expiry `JWT_EXPIRE_HOURS`).
- `get_current_user` FastAPI dependency decoding Bearer token and returning `{"username": ..., "role": ...}` (used for `edited_by` audit logs).
- Router exposing `POST /api/auth/login` and `GET /api/auth/me`.

#### [NEW] `backend/app.py`
- `lifespan` hook running `init_db()` on startup (with retry logging).
- CORS middleware configured from `settings.CORS_ORIGINS`.
- Registers routers: `auth`, `employees`, `logs`, `cameras`, `reports`.
- `GET /api/health` returning DB status, active storage mode, and loaded embedding count.

#### [NEW] `backend/routers/employees.py`
- `GET /api/employees` — list employees (with optional `search`, `include_inactive`), plus `has_embedding` boolean from `employee_db.npz`.
- `GET /api/employees/shifts` — list shifts from `dbo.shifts`.
- `POST /api/employees` — multipart form (`emp_id`, `full_name`, `department`, `designation`, `shift_id`, `photo: UploadFile`): validates image bytes, extracts 512-d face embedding via `FaceEmbedder` (returns `400` if no face / blurry / too small), saves compressed avatar to `DATA_DIR/employees/<emp_id>.jpg`, upserts `dbo.employees`, atomically updates `employee_db.npz`.
- `PATCH /api/employees/{emp_id}/toggle` — toggles `is_active` (or accepts explicit `is_active` boolean).
- `GET /api/employees/{emp_id}/photo` — streams enrollment JPEG (`image/jpeg`).

#### [NEW] `backend/routers/logs.py`
- `GET /api/logs` — paginated (`page`, `page_size`) & filtered (`date`, `emp_id`, `camera_id`, `include_deleted`) punch logs with total count.
- `GET /api/logs/{log_id}/snapshot` — streams JPEG bytes from `dbo.attendance_snapshots`, disk, or S3 via `shared.storage.load_snapshot`.
- `PATCH /api/logs/{log_id}` — updates `iso_time` preserving `original_time`, sets `source='MANUAL_EDIT'`, `edited_by=user["username"]`, `edit_reason`.
- `DELETE /api/logs/{log_id}` — soft deletes (`is_deleted=1`) with optional `reason` query/body param and `edited_by` audit.
- `POST /api/logs/manual` — inserts a manual punch (`source='MANUAL'`, `edited_by`, `edit_reason`).

#### [NEW] `backend/routers/cameras.py`
- `GET /api/cameras` — list cameras.
- `POST /api/cameras` — create camera (`camera_id`, `label`, `rtsp_url`, `doorway`, `is_enabled`).
- `PATCH /api/cameras/{camera_id}` — update camera fields / toggle `is_enabled` or `doorway`.
- `DELETE /api/cameras/{camera_id}` — delete camera.

#### [NEW] `backend/routers/reports.py`
- `GET /api/reports/daily?date=YYYY-MM-DD&department=...` — daily First-In, Last-Out, total duration (`HH:MM` & minutes), punch count, shift info, and `On-Time` / `Late` / `Absent` status.
- `GET /api/reports/export.csv?date=YYYY-MM-DD&department=...` — streams RFC-4180 CSV with `Content-Disposition: attachment; filename="attendance-YYYY-MM-DD.csv"`.

---

### 5. Next.js 15 Frontend (`frontend/`)

Dark minimalist theme tokens:
- Background: `#09090b` (`zinc-950`)
- Card / Surface: `#18181b` (`zinc-900`)
- Border: `#27272a` (`zinc-800`)
- Crisp typography (`Inter` via `next/font/google`), subtle emerald/amber/rose status pills.

#### [NEW] `frontend/package.json`, `tsconfig.json`, `next.config.ts`, `postcss.config.mjs`
- Next.js `15.x`, React `19.x`, TypeScript `5.x`, Tailwind CSS `4.x` (`@tailwindcss/postcss`), `lucide-react`.
- `next.config.ts` with dev rewrite forwarding `/api/:path*` to `http://127.0.0.1:8000/api/:path*` (controlled by `API_PROXY_TARGET`).

#### [NEW] `frontend/src/lib/api.ts`
- Typed interfaces for `Employee`, `Shift`, `AttendanceLog`, `Camera`, `DailyReportRow`, `PaginatedLogs`.
- JWT helpers (`getToken`, `setToken`, `clearToken`, `getUser`, `setUser`) using `localStorage`.
- `apiFetch()` adding `Authorization: Bearer <token>`, handling `401` redirect to `/login`.
- `fetchAuthorizedBlobUrl(path)` for securely rendering employee avatars & captured face snapshots inside `<img>` tags.
- Typed endpoint wrappers + CSV download helper.

#### [NEW] `frontend/src/app/layout.tsx` & `globals.css`
- Root layout with dark background `#09090b`, `Inter` font, metadata.
- `globals.css` with `@import "tailwindcss";` and custom scrollbar / focus styling.

#### [NEW] `frontend/src/components/Navbar.tsx`
- Top minimalist navigation bar (`Logs`, `Employees`, `Cameras`, `Reports`), current user badge, live connection dot, and Logout button. Hidden on `/login`.

#### [NEW] `frontend/src/components/SnapshotModal.tsx`
- Side-by-side comparison modal: **Captured Face Crop** vs **Enrollment Avatar**, displaying employee name/ID, camera label, timestamp, confidence %, and source badge. Handles Escape key and backdrop click, revokes blob URLs on close.

#### [NEW] `frontend/src/components/TimeCorrectionModal.tsx`
- Modal allowing admins to edit punch timestamp (`datetime-local`), enter mandatory audit `edit_reason`, displays original timestamp if previously edited, submits `PATCH /api/logs/{id}`, and refreshes table.

#### [NEW] `frontend/src/app/login/page.tsx`
- Clean dark-mode admin sign-in card calling `POST /api/auth/login` with inline error handling.

#### [NEW] `frontend/src/app/page.tsx` (Live Attendance Logs)
- Filter bar: Date picker, Employee ID/search, Camera dropdown, Refresh + Auto-refresh toggle (10s), "Add Manual Punch" modal/inline drawer.
- Summary stat strip (Total Punches, Unique Employees, Manual Edits, Active Cameras).
- Paginated punch table: Enrollment Avatar, Employee (name + ID), Timestamp (with tooltip/badge when edited), Camera, Confidence bar/percentage, Source badge (`CAMERA`, `MANUAL`, `MANUAL_EDIT`), Actions (`View Snapshot`, `Edit Time`, `Delete`).

#### [NEW] `frontend/src/app/employees/page.tsx`
- Directory table with avatar thumbnail, ID, Name, Department, Designation, Shift, Embedding status pill, Active/Inactive toggle switch.
- Slide-over / drawer **"Enroll Employee"** form with drag-and-drop image picker, live circular preview, shift selector, department/designation inputs, multipart upload to `POST /api/employees`.

#### [NEW] `frontend/src/app/cameras/page.tsx`
- Responsive card/table list of RTSP streams with masked/toggleable URL display, Doorway badge, Enabled toggle (`PATCH`), Edit modal, Delete confirmation, and **"Add Camera"** form (`POST`).

#### [NEW] `frontend/src/app/reports/page.tsx`
- Date & Department filters, KPI summary cards (Present, Late, On-Time, Absent), Daily First-In / Last-Out table with formatted duration and status badge, and one-click **"Export CSV"** button.

---

### 6. Ubuntu 24.04 LTS Deployment (`deploy/`)

#### [NEW] `deploy/scripts/setup_ubuntu.sh`
- Strict bash (`set -euo pipefail`), checks root/sudo.
- Installs system packages: `intel-opencl-icd`, `intel-level-zero-gpu`, `level-zero`, `vainfo`, `curl`, `ca-certificates`, `gnupg`, `unixodbc-dev`, `nginx`, `libgl1`, `libglib2.0-0`, `ffmpeg`.
- Adds Microsoft Ubuntu 24.04 apt repository and installs `msodbcsql18` (`ACCEPT_EULA=Y`).
- Installs `uv` and `bun` system-wide/for service user.
- Creates `/opt/attendance/data/{employees,snapshots,ov_cache}`, sets ownership & adds service user to `render` and `video` groups for Intel UHD 630 GPU access.
- Sets up Python 3.12 `.venv` via `uv sync` and installs/builds frontend via `bun install && bun run build`.

#### [NEW] `deploy/systemd/attendance-engine.service`
- `Restart=always`, `RestartSec=5`, `SupplementaryGroups=render video`, `Nice=-5`, `EnvironmentFile=/opt/attendance/.env`, runs `/opt/attendance/.venv/bin/python -m engine.main`.

#### [NEW] `deploy/systemd/attendance-web.service`
- `Restart=always`, `RestartSec=5`, `EnvironmentFile=/opt/attendance/.env`, runs FastAPI (`127.0.0.1:8000`) and Next.js (`127.0.0.1:3000`) (adjusted if user prefers a separate `attendance-api.service`).

#### [NEW] `deploy/nginx/attendance.conf`
- Reverse proxy on port 80 with `client_max_body_size 15M`:
  - `/api/` -> `http://127.0.0.1:8000` (with forwarded headers & SSE/streaming timeouts)
  - `/media/` -> `alias /opt/attendance/data/;` (with `autoindex off;`)
  - `/` -> `http://127.0.0.1:3000` (with WebSocket/Upgrade headers)

#### [NEW] `deploy/scripts/cleanup_snapshots.sh`
- Safe retention script (`set -euo pipefail`) reading `DATA_DIR` from `.env` (defaulting to `/opt/attendance/data`) and deleting `YYYY-MM-DD` snapshot directories older than 60 days using `find -mindepth 1 -maxdepth 1 -type d -mtime +60`.

---

## Verification Plan

### Automated Tests & Static Checks
Once approved and implemented, execute:
1. **Python environment & dependency resolution:**
   ```powershell
   uv sync
   ```
   (Fallback if editable build needs it: `uv venv --python 3.12; uv pip install -e .`)
2. **Python syntax compilation across all packages:**
   ```powershell
   .\.venv\Scripts\python.exe -m py_compile shared\__init__.py shared\config.py shared\db.py shared\embedder.py shared\storage.py engine\__init__.py engine\main.py engine\detector.py engine\recognizer.py engine\cli_enroll.py backend\__init__.py backend\app.py backend\auth.py backend\routers\__init__.py backend\routers\employees.py backend\routers\logs.py backend\routers\cameras.py backend\routers\reports.py
   ```
3. **Frontend dependencies & TypeScript type check:**
   ```powershell
   cd frontend; bun install; bunx tsc --noEmit
   ```
4. **Bash script syntax check (if `bash` is available):** `bash -n deploy/scripts/setup_ubuntu.sh deploy/scripts/cleanup_snapshots.sh`.

### Manual Verification (Post-Build)
1. Copy `.env.example` to `.env`, set `MSSQL_PASSWORD`, `JWT_SECRET`, and `ADMIN_DEFAULT_PASSWORD`.
2. Ensure SQL Server (`192.168.10.8:1433`, DB `OMS`) is reachable and run `backend/app.py` once to confirm `init_db()` creates all 6 tables, indexes, General Shift, and default admin account.
3. Enroll at least one employee via `/employees` UI or `python -m engine.cli_enroll --input ./raw_photos`, verifying `data/employee_db.npz` and `data/employees/<emp_id>.jpg` are created.
4. Start `engine.main` against a test RTSP stream or camera record and confirm attendance logs + snapshots appear on `/` and in `/reports` CSV export.
