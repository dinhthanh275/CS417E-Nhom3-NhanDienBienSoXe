"""
    ketqua.mp4        video ghép từ các khung đã vẽ khung (phát đúng nhịp thời gian của video gốc)
    frames/           ảnh đã vẽ khung, vd frame_003_t0002s.jpg (khung thứ 3, giây thứ 2)
    plates.csv        biển số, loại xe, giây đầu/cuối, số khung thấy, độ tin cậy
    summary.json      số xe theo loại, danh sách biển, tiến độ, thời gian xử lý
Không dùng tracker: ở 1 khung/giây xe đã đi quá xa giữa hai khung nên không nối được.
Vì vậy:
  - Số xe theo loại = số lớn nhất thấy trong MỘT khung (không phải tổng xe đã đi qua).
  - Biển số được gom trùng bằng cách so khớp chuỗi giữa các khung.
"""
import csv
import json
import math
import re
import time
from collections import Counter
from datetime import datetime
from difflib import SequenceMatcher

import cv2

import pipeline as P

JOBS_DIR = P.BASE / "jobs"

EVERY_SECONDS = 1.0     # lấy 1 khung mỗi bấy nhiêu giây video
MAX_FRAMES = 120        # tối đa số khung xử lý cho một video (video dài hơn thì tự thưa ra)
MAX_SIDE = 1600         # thu nhỏ khung quá lớn để CPU xử lý nhanh hơn (giống endpoint ảnh)
VIDEO_MAX_OCR = 10      # tối đa số biển OCR mỗi khung (cảnh đông xe sẽ không bị chạy quá lâu)
SIMILAR = 0.85          # hai biển giống nhau từ mức này trở lên thì coi là cùng một biển


# Thư mục kết quả
def safe_name(name):
    stem = re.sub(r"\.[^.]+$", "", name or "video")
    return re.sub(r"[^\w\-]+", "_", stem, flags=re.UNICODE).strip("_")[:40] or "video"


def make_job_dir(video_name):
    """Tạo jobs/<thời gian>_<tên video>/frames và trả về đường dẫn thư mục job."""
    job_dir = JOBS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{safe_name(video_name)}"
    (job_dir / "frames").mkdir(parents=True, exist_ok=True)
    return job_dir


# Gộp kết quả các khung
def summarize(frames):
    """
    frames: [{"n", "t", "found": [{type, plate, plate_conf, layout}]}]
    Trả về (counts, plates). counts = số lớn nhất mỗi loại xe thấy trong một khung.
    """
    counts = Counter()
    for f in frames:
        per_frame = Counter(v["type"] for v in f["found"])
        for t, c in per_frame.items():
            counts[t] = max(counts[t], c)

    clusters = []   # mỗi cụm = một biển số thực tế, gom từ nhiều lần đọc
    for f in frames:
        for v in f["found"]:
            plate = v["plate"]
            if not plate:
                continue
            for c in clusters:
                if any(SequenceMatcher(None, plate, p).ratio() >= SIMILAR for p in c["votes"]):
                    break
            else:
                c = {"votes": Counter(), "conf": Counter(), "types": Counter(),
                     "layouts": Counter(), "frames": set(), "first": f["t"], "last": f["t"]}
                clusters.append(c)
            c["votes"][plate] += 1
            c["conf"][plate] += v.get("plate_conf", 0.0)
            if v["type"] != "unknown":
                c["types"][v["type"]] += 1
            c["layouts"][v.get("layout", "")] += 1
            c["frames"].add(f["n"])
            c["first"] = min(c["first"], f["t"])
            c["last"] = max(c["last"], f["t"])

    plates = []
    for c in clusters:
        best = max(c["votes"], key=lambda p: (c["votes"][p], c["conf"][p]))
        plates.append({
            "plate": best,
            "type": c["types"].most_common(1)[0][0] if c["types"] else "unknown",
            "layout": c["layouts"].most_common(1)[0][0],
            "plate_conf": round(c["conf"][best] / c["votes"][best], 2),
            "frames_seen": len(c["frames"]),
            "first_t": round(c["first"], 1),
            "last_t": round(c["last"], 1),
        })
    plates.sort(key=lambda p: p["first_t"])
    return dict(counts), plates


# Ghi file
def write_atomic(path, text, encoding="utf-8"):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding=encoding)
    tmp.replace(path)


def write_outputs(job_dir, info, frames):
    counts, plates = summarize(frames)
    summary = dict(info)
    summary["counts"] = counts
    summary["plates"] = plates
    summary["frames"] = [{"n": f["n"], "t": f["t"], "vehicles": len(f["found"]),
                          "plates": [v["plate"] for v in f["found"] if v["plate"]]}
                         for f in frames]
    write_atomic(job_dir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2))

    # utf-8-sig để Excel mở tiếng Việt không bị lỗi font
    rows = ["plate,type,first_second,last_second,frames_seen,confidence"]
    for p in plates:
        rows.append(f'{p["plate"]},{p["type"]},{p["first_t"]},{p["last_t"]},'
                    f'{p["frames_seen"]},{p["plate_conf"]}')
    write_atomic(job_dir / "plates.csv", "\n".join(rows) + "\n", encoding="utf-8-sig")
    return summary


# Chạy một job
def open_writer(path, fps, size):
    """Mở file video kết quả. Thử H.264 (avc1) trước, không có thì dùng mp4v. Trả về None nếu cả hai đều lỗi."""
    for code in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, size)
        if w.isOpened():
            return w
        w.release()
    return None


def shrink(frame):
    h, w = frame.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return frame


def run_video_job(video_path, job_dir, video_name=None, every=EVERY_SECONDS,
                  lock=None, on_update=None, should_cancel=None):
    """
    Xử lý video, ghi kết quả vào job_dir. Trả về dict summary cuối cùng.
      lock          dùng chung với endpoint ảnh (giữ lock cho từng khung)
      on_update     gọi sau mỗi khung với dict summary hiện tại
      should_cancel hàm trả True khi người dùng bấm dừng
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Không mở được video. Hãy thử định dạng MP4 (H.264).")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 240:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if total_frames else 0.0

    step = max(int(round(fps * every)), 1)
    if total_frames:
        step = max(step, math.ceil(total_frames / MAX_FRAMES))   # video dài thì thưa ra cho đủ trần
    planned = math.ceil(total_frames / step) if total_frames else 0

    info = {"video": video_name or str(video_path), "status": "running",
            "every_seconds": round(step / fps, 2), "duration_seconds": round(duration, 1),
            "frames_total": planned, "frames_done": 0, "seconds_elapsed": 0.0,
            "started": datetime.now().isoformat(timespec="seconds"), "error": ""}
    frames, t0 = [], time.time()
    # Mỗi khung mẫu đại diện cho `every` giây video gốc nên phát ở fps = 1/every để đúng nhịp thời gian
    result_fps = fps / step
    writer = None
    writer_failed = False

    def flush():
        info["seconds_elapsed"] = round(time.time() - t0, 1)
        summary = write_outputs(job_dir, info, frames)
        if on_update:
            on_update(summary)
        return summary

    flush()
    idx, n = -1, 0
    try:
        while True:
            if should_cancel and should_cancel():
                info["status"] = "cancelled"
                break
            if not cap.grab():
                break
            idx += 1
            if idx % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            n += 1
            t = idx / fps
            frame = shrink(frame)

            t_frame = time.time()
            if lock:
                with lock:
                    out, found = P.process_frame(frame, max_ocr=VIDEO_MAX_OCR)
            else:
                out, found = P.process_frame(frame, max_ocr=VIDEO_MAX_OCR)

            cv2.imwrite(str(job_dir / "frames" / f"frame_{n:03d}_t{int(t):04d}s.jpg"), out,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            if writer is None and not writer_failed:
                writer = open_writer(job_dir / "ketqua.mp4", result_fps,
                                     (out.shape[1], out.shape[0]))
                writer_failed = writer is None
                if writer is not None:
                    info["result_video"] = "ketqua.mp4"
            if writer is not None:
                writer.write(out)
            frames.append({"n": n, "t": round(t, 1), "found": found})
            info["frames_done"] = n
            info["frames_total"] = max(planned, n)
            print(f"[VIDEO] khung {n}/{info['frames_total']} (giây {t:.0f}): "
                  f"{len(found)} xe, {sum(1 for v in found if v['plate'])} biển, "
                  f"{time.time() - t_frame:.1f}s")
            flush()
        if info["status"] == "running":
            info["status"] = "done"
    except KeyboardInterrupt:
        info["status"] = "cancelled"
        flush()
        raise
    except Exception as e:
        info["status"] = "error"
        info["error"] = str(e) or "Xử lý video thất bại."
        flush()
        raise
    finally:
        cap.release()
        if writer is not None:
            writer.release()   # đóng file để ketqua.mp4 mở được, kể cả khi dừng giữa chừng

    if n == 0 and info["status"] == "done":
        info["status"] = "error"
        info["error"] = "Không đọc được khung hình nào từ video."
    return flush()