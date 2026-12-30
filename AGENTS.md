# Project Rules & Development Workflow

## Target Environment
- **Production Server:** Bare-metal Windows 10 Pro (`HP 280 Pro G8`, `i7-11700`, `Intel UHD Graphics 750`, `16 GB RAM`). No Ubuntu, Docker, or WSL.
- **Database:** MS SQL Server (`192.168.10.8:1433`, database `OMS`) via `pyodbc` + `ODBC Driver 18 for SQL Server`.
- **Tooling:** Use `uv` (Python 3.12) for Python dependencies/execution and `bun` for Next.js frontend dependencies/builds. Never use `pip` or `npm`.
- **Workspace Root:** Create all project directories (`shared/`, `engine/`, `backend/`, `frontend/`, `deploy/windows/`, `data/`) directly in the repository root.

## Mandatory Technical Safeguards
1. **Windows OpenVINO DLL Preload (`shared/embedder.py`):** On `os.name == "nt"`, locate `openvino/libs`, register it with `os.add_dll_directory()` and `PATH`, and preload `openvino.dll` via `ctypes.CDLL(...)` BEFORE importing `onnxruntime` to prevent `Error 126`.
2. **Dependency Pins (`pyproject.toml`):** Pin `onnxruntime-openvino==1.24.1`, `openvino==2025.4.1`, and `bcrypt>=4.0.0,<4.1.0` alongside `passlib[bcrypt]>=1.7.4`.
3. **RTSP Over TCP (`engine/main.py`):** Set `os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|max_delay;500000"` BEFORE `import cv2`.
4. **Live MJPEG Preview:** Keep `opencv-python-headless`. Have `engine/main.py` write throttled (~6 FPS) annotated JPEGs atomically (`os.replace`) to `DATA_DIR/previews/{camera_id}.jpg`, streamed by `GET /api/cameras/{camera_id}/live`.
5. **Employee ID Sanitization:** Strip trailing `.jpg`, `.jpeg`, `.png`, `.webp` extensions and whitespace from `emp_id` in both `engine/cli_enroll.py` and `backend/routers/employees.py`.
6. **Runtime Data Isolation:** All runtime state (`employee_db.npz`, `employees/`, `snapshots/`, `previews/`, `ov_cache/`) must resolve strictly from `DATA_DIR` (configured via `.env`, outside Git on the server).
7. **Frontend Media Auth (`frontend/`):** Use Tailwind CSS v4 (`@tailwindcss/postcss` and `@import "tailwindcss";` in `globals.css`). Fetch avatars, snapshots, and MJPEG previews using authenticated `fetch()` blob URLs (revoked on unmount), never JWTs in query strings.

## Development & Verification Workflow
- Write code locally, verify statically, and push to GitHub (`main`). Never start long-running CCTV/server processes on the dev laptop.
- Before finishing any task, run:
  - `.\.venv\Scripts\python.exe -m py_compile` on all modified Python files.
  - `bunx tsc --noEmit` inside `frontend/` when TypeScript/TSX files change.
- Update checkboxes (`- [x]`) in `IMPLEMENTATION_PLAN.md` as each file/phase is completed.