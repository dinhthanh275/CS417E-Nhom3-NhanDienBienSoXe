"""
Chạy:   uvicorn app:app --port 8000
Mở:     http://127.0.0.1:8000

Endpoint:
    POST /predict                ảnh -> kết quả ngay
    POST /video                  video ngắn -> tạo job chạy nền, kết quả ghi vào thư mục jobs/
    GET  /video/{id}             tiến độ + kết quả tạm thời của job
    GET  /video/{id}/frame/{n}   ảnh đã vẽ khung của khung thứ n
    POST /video/{id}/cancel      dừng job (các khung đã xong vẫn được giữ)
"""
import base64
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from pipeline import BASE, process_frame   # nạp model một lần khi khởi động server
import video as V

WEB_DIR = BASE / "web"
RESULT_DIR = BASE / "results"
RESULT_DIR.mkdir(exist_ok=True)
V.JOBS_DIR.mkdir(exist_ok=True)

MAX_SIDE = 1600        # thu nhỏ ảnh quá lớn để CPU xử lý nhanh hơn
MAX_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 300 * 1024 * 1024
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

lock = threading.Lock()   # model dùng chung, xử lý lần lượt từng ảnh / từng khung hình

jobs = {}                 # job_id -> trạng thái
jobs_lock = threading.Lock()

app = FastAPI(title="Nhận diện phương tiện và biển số xe")


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


# Ảnh 
@app.post("/predict")
def predict(file: UploadFile = File(...)):
    data = file.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Ảnh quá lớn (tối đa 10 MB).")

    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "File tải lên không phải ảnh hợp lệ.")

    h, w = frame.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    t0 = time.time()
    with lock:
        out, found = process_frame(frame)
    seconds = round(time.time() - t0, 2)

    cv2.imwrite(str(RESULT_DIR / f"ketqua_{int(time.time())}.jpg"), out)

    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    image_b64 = base64.b64encode(buf).decode()
    plates_ok = [v for v in found if v["plate"]]
    return {
        "image": f"data:image/jpeg;base64,{image_b64}",
        "vehicles": found,
        "mode": "plates" if plates_ok else "count",   # count = cảnh xa, chỉ thống kê số xe
        "seconds": seconds,
    }


# Video
def run_job(job_id, src, job_dir, name, every):
    job = jobs[job_id]

    def on_update(summary):
        job["summary"] = summary

    try:
        summary = V.run_video_job(src, job_dir, video_name=name, every=every, lock=lock,
                                  on_update=on_update,
                                  should_cancel=lambda: job["cancel"])
        job["summary"] = summary
        job["status"] = summary["status"]
        job["error"] = summary.get("error", "")
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e) or "Xử lý video thất bại."


@app.post("/video")
def create_video_job(file: UploadFile = File(...), every: float = Form(V.EVERY_SECONDS)):
    if not (0.2 <= every <= 30):
        raise HTTPException(400, "Khoảng lấy mẫu phải từ 0.2 đến 30 giây.")

    with jobs_lock:
        if any(j["status"] in ("uploading", "running") for j in jobs.values()):
            raise HTTPException(409, "Đang xử lý một video khác. Hãy đợi video đó xong hoặc bấm dừng.")
        job_id = uuid.uuid4().hex[:10]
        name = file.filename or "video"
        job_dir = V.make_job_dir(name)
        jobs[job_id] = {"status": "uploading", "error": "", "cancel": False,
                        "dir": job_dir, "name": name, "summary": None}

    ext = Path(name).suffix.lower()
    if ext not in VIDEO_EXTS:
        ext = ".mp4"
    src = job_dir / f"input{ext}"
    size = 0
    try:
        with open(src, "wb") as f:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(413, "Video quá lớn (tối đa 300 MB).")
                f.write(chunk)
    except Exception:
        src.unlink(missing_ok=True)
        jobs.pop(job_id, None)      # nhả chỗ để lần gửi sau không bị chặn
        raise

    jobs[job_id]["status"] = "running"
    threading.Thread(target=run_job, args=(job_id, src, job_dir, name, every),
                     daemon=True).start()
    return {"job_id": job_id, "dir": str(job_dir)}


def get_job(job_id):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Không tìm thấy công việc (máy chủ có thể đã khởi động lại). "
                                 "Kết quả đã xong vẫn nằm trong thư mục jobs.")
    return job


@app.get("/video/{job_id}")
def video_status(job_id: str):
    job = get_job(job_id)
    s = job["summary"] or {}
    return {"status": job["status"], "error": job["error"], "dir": str(job["dir"]),
            "frames_done": s.get("frames_done", 0), "frames_total": s.get("frames_total", 0),
            "seconds_elapsed": s.get("seconds_elapsed", 0),
            "every_seconds": s.get("every_seconds"),
            "counts": s.get("counts", {}), "plates": s.get("plates", []),
            "frames": s.get("frames", [])}


@app.get("/video/{job_id}/frame/{n}")
def video_frame(job_id: str, n: int):
    job = get_job(job_id)
    found = sorted((job["dir"] / "frames").glob(f"frame_{n:03d}_*.jpg"))
    if not found:
        raise HTTPException(404, "Chưa có khung hình này.")
    return FileResponse(found[0], media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})


@app.post("/video/{job_id}/cancel")
def video_cancel(job_id: str):
    get_job(job_id)["cancel"] = True
    return {"ok": True}