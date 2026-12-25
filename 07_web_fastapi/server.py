"""
Option B: FastAPI + HTML5 Web Local Console Backend (Instant Bind + Async MJPEG + Proxy-Proof Browser Launch).
Fixes:
  1. Async background engine initialization -> HTTP server responds in < 1s (no ERR_CONNECTION_REFUSED!)
  2. Async MJPEG generator with disconnect handling -> zero Starlette threadpool starvation on refresh
  3. Lazy matplotlib/sklearn import -> fast cold start
  4. Automatic free port detection (8000 -> 8010) & opens browser ONLY after /api/health returns 200 OK
"""

from __future__ import annotations

import asyncio
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "05_src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vision_core.config import bootstrap_env
bootstrap_env(PROJECT_ROOT)

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SourceReq(BaseModel):
    source: str


class ModeReq(BaseModel):
    mode: str


def _make_loading_jpg(text: str = "Loading OpenVINO Intel GPU Engine...") -> bytes:
    canvas = np.full((540, 960, 3), (15, 23, 42), dtype=np.uint8)
    cv2.putText(canvas, text, (140, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (56, 189, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, "YOLO11 + SCRFD-10G + ArcFace-R50 (Ready in 2-5s)", (150, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (148, 163, 184), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


class _WebRuntime:
    def __init__(self) -> None:
        self.system = None
        self.state = "idle"  # idle | loading | ready | error
        self.error_msg = ""
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.latest_jpg: bytes = _make_loading_jpg()
        self.latest_result_dict: dict = {}

    def start_async(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self.state = "loading"
        self._thread = threading.Thread(target=self._loop, name="WebVisionLoop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        if self.system is not None:
            self.system.stop()
            self.system = None
        self.state = "idle"

    def _loop(self) -> None:
        try:
            from vision_core.pipeline import VisionSystem

            sys_obj = VisionSystem(PROJECT_ROOT)
            sys_obj.start()
            self.system = sys_obj
            self.state = "ready"
        except Exception as e:
            self.state = "error"
            self.error_msg = repr(e)
            with self._lock:
                self.latest_jpg = _make_loading_jpg(f"Engine Error: {str(e)[:50]}")
            return

        while not self._stop.is_set():
            annotated, result = self.system.step()
            if annotated is not None and result is not None:
                ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                with self._lock:
                    if ok:
                        self.latest_jpg = buf.tobytes()
                    self.latest_result_dict = result.to_dict()
            self._stop.wait(0.015)


runtime = _WebRuntime()


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime.start_async()
    try:
        yield
    finally:
        runtime.stop()


app = FastAPI(title="工业级视觉检测系统 Web 控制台", version="1.1.0", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health():
    sys_obj = runtime.system
    return {
        "status": "ok",
        "engine_state": runtime.state,
        "error": runtime.error_msg,
        "device": sys_obj.device if sys_obj else "loading",
        "source": sys_obj.grabber.source if sys_obj else "",
        "mode": sys_obj.run_mode if sys_obj else "",
        "employee_count": sys_obj.face_pipeline.gallery.count_employees() if sys_obj else 0,
    }


@app.get("/api/video_feed")
async def video_feed(request: Request):
    async def gen():
        while True:
            if await request.is_disconnected():
                break
            with runtime._lock:
                jpg = runtime.latest_jpg
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(0.035)

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            with runtime._lock:
                payload = dict(runtime.latest_result_dict)
            if payload and runtime.system is not None:
                payload["employee_count"] = runtime.system.face_pipeline.gallery.count_employees()
                payload["engine_state"] = runtime.state
                await ws.send_json(payload)
            else:
                await ws.send_json({"engine_state": runtime.state, "error": runtime.error_msg})
            await asyncio.sleep(0.15)
    except WebSocketDisconnect:
        return
    except Exception:
        return


def _require_ready():
    if runtime.system is None:
        raise HTTPException(503, f"引擎正在初始化中 (state={runtime.state})，请2秒后重试")
    return runtime.system


@app.post("/api/source")
def change_source(req: SourceReq):
    sys_obj = _require_ready()
    sys_obj.switch_source(req.source)
    return {"ok": True, "source": req.source}


@app.post("/api/mode")
def change_mode(req: ModeReq):
    sys_obj = _require_ready()
    if req.mode not in ("all", "traffic_light", "industrial_stack", "face_only"):
        raise HTTPException(400, f"Invalid mode: {req.mode}")
    sys_obj.set_mode(req.mode)
    return {"ok": True, "mode": req.mode}


@app.get("/api/employees")
def list_employees():
    sys_obj = _require_ready()
    recs = sys_obj.face_pipeline.gallery.list_employees()
    return {
        "employees": [
            {
                "employee_id": r.employee_id,
                "name": r.name,
                "department": r.department,
                "template_count": r.template_count,
                "enrolled_at": r.enrolled_at,
            }
            for r in recs
        ]
    }


@app.post("/api/employees/enroll")
async def enroll_employee(
    employee_id: str = Form(...),
    name: str = Form(...),
    department: str = Form("智能制造车间"),
    use_live_frame: bool = Form(False),
    strict_quality: bool = Form(True),
    files: Optional[List[UploadFile]] = File(None),
):
    sys_obj = _require_ready()
    images: List[np.ndarray] = []
    if use_live_frame:
        live = sys_obj.get_latest_raw_frame()
        if live is not None:
            images.append(live)
    if files:
        for uf in files:
            raw = await uf.read()
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                images.append(img)

    if not images:
        return JSONResponse({"ok": False, "message": "未提供有效图像或无法获取实时帧"}, status_code=400)

    ok, msg = sys_obj.face_pipeline.enroll_from_images(
        employee_id=employee_id,
        name=name,
        department=department,
        images_bgr=images,
        strict_quality=strict_quality,
    )
    return JSONResponse({"ok": ok, "message": msg}, status_code=200 if ok else 400)


@app.delete("/api/employees/{employee_id}")
def delete_employee(employee_id: str):
    sys_obj = _require_ready()
    deleted = sys_obj.face_pipeline.gallery.delete_employee(employee_id)
    if not deleted:
        raise HTTPException(404, f"Employee {employee_id} not found")
    return {"ok": True, "deleted": employee_id}


@app.get("/api/events")
def get_events(limit: int = 30):
    if runtime.system is None:
        return {"events": []}
    return {"events": runtime.system.events.recent_events(limit=limit)}


@app.post("/api/eval/export")
def export_eval():
    # Lazy import matplotlib + sklearn ONLY on click
    from vision_core.eval import generate_thesis_evaluation_report

    real_face_npz = PROJECT_ROOT / "03_data" / "eval_reports" / "face_eval_real.npz"
    summary = generate_thesis_evaluation_report(
        PROJECT_ROOT,
        face_eval_npz=real_face_npz if real_face_npz.exists() else None,
    )
    eval_root = PROJECT_ROOT / "03_data" / "eval_reports"
    urls = []
    for fp in summary["figures"]:
        rel = Path(fp).resolve().relative_to(eval_root.resolve()).as_posix()
        urls.append(f"/api/eval/file/{rel}")
    summary["figure_urls"] = urls
    return summary


@app.get("/api/eval/file/{rel_path:path}")
def get_eval_file(rel_path: str):
    eval_root = (PROJECT_ROOT / "03_data" / "eval_reports").resolve()
    target = (eval_root / rel_path).resolve()
    if not str(target).startswith(str(eval_root)) or not target.exists():
        raise HTTPException(404, "Evaluation file not found")
    return FileResponse(str(target))


def _pick_free_port(preferred: int = 8000) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred


def _open_browser_when_ready(url: str) -> None:
    """Wait until local HTTP server responds 200 OK (bypassing any system proxy!), then launch browser."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(80):
        try:
            with opener.open(f"{url}/api/health", timeout=1.0) as resp:
                if resp.status == 200:
                    print(f"[WEB READY] Opening browser -> {url}")
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.25)


def main() -> None:
    import uvicorn

    port = _pick_free_port(8000)
    url = f"http://127.0.0.1:{port}"
    print("=" * 68)
    print(f"  Industrial Vision Web Console starting at: {url}")
    print("  NOTE: Keep this terminal window open while using the Web UI.")
    print("=" * 68)
    threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
