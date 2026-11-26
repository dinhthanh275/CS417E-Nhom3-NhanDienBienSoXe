import os
import sys
from pathlib import Path

# Đường dẫn và cache
BASE = Path(__file__).resolve().parent
CACHE = BASE / "cache"
MODELS = BASE / "models"
for d in (CACHE / "torch", CACHE / "ultralytics", CACHE / "paddlex", MODELS):
    d.mkdir(parents=True, exist_ok=True)

os.environ["TORCH_HOME"] = str(CACHE / "torch")
os.environ["YOLO_CONFIG_DIR"] = str(CACHE / "ultralytics")
os.environ["PADDLE_PDX_CACHE_HOME"] = str(CACHE / "paddlex")
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"  # bỏ bước dò mạng, model đã tải thì chạy offline được
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")         # tránh lỗi OMP khi torch và paddle cùng tồn tại trên Windows

import re
import cv2
import numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR
from plate_geom import deskew_plate  # nắn thẳng biển nghiêng

# Cấu hình
VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # class id trong COCO
try:
    import torch
    GPU = torch.cuda.is_available()
except Exception:
    GPU = False

IMGSZ = 1280 if GPU else 960    # cỡ ảnh cho model phương tiện. 640 = nhanh hơn, 1280 = bắt xe xa tốt hơn
PLATE_IMGSZ = 1280              # cỡ ảnh khi quét biển số trên cả ảnh (lớn để bắt biển nhỏ)
VEHICLE_CONF = 0.40             # ngưỡng tin cậy tối thiểu cho phương tiện (tránh bắt khung dư thừa)
NESTED_IOS_THRESH = 0.75        # tỉ lệ diện tích khung con nằm trong khung mẹ để coi là trùng lặp

# Cổng chất lượng: chỉ xuất biển số khi đủ lớn, OCR tin cậy và đúng định dạng VN
MIN_PLATE_W = 36        # px, biển hẹp hơn thì bỏ qua, không OCR (chỉ để loại biển quá nhỏ, không thể đọc)
MIN_PLATE_H = 12        # px
MIN_OCR_CONF = 0.50     # độ tin cậy OCR tối thiểu (bộ lọc chính là PLATE_RE, conf chỉ là lớp phụ)
PLATE_MARGIN = 0.15     # cắt rộng khung biển thêm tỉ lệ này mỗi phía để biển nghiêng nằm trọn trong ảnh cắt khi nắn thẳng
DISAGREE_CONF = 0.55    # độ tin cậy tối đa khi 2 biến thể tiền xử lý đọc ra 2 chuỗi khác nhau
MAX_OCR_PLATES = 20     # tối đa số biển OCR trong một ảnh (biển lớn nhất trước) để cảnh đông xe không chạy quá lâu
DEBUG_PLATES = True     # in lý do mỗi biển bị loại / được nhận ra cửa sổ chạy uvicorn. Chạy ổn rồi thì đặt False

# 2 số tỉnh + 1 chữ seri + (chữ/số phụ, tùy chọn) + 4-5 số
PLATE_RE = re.compile(r"^\d{2}[A-Z][A-Z0-9]?\d{4,5}$")
DEBUG_DIR = BASE / "results" / "debug"  # ảnh cắt biển trước/sau khi nắn (khi DEBUG_PLATES = True)

# Có GPU và đã có yolov8m.pt trong models/ thì dùng bản m (chính xác hơn), không thì bản n
VEHICLE_WEIGHTS = "yolov8m.pt" if GPU and (MODELS / "yolov8m.pt").exists() else "yolov8n.pt"
print(f"[YOLO] GPU={GPU}, model phương tiện: {VEHICLE_WEIGHTS}, imgsz={IMGSZ}")
vehicle_model = YOLO(str(MODELS / VEHICLE_WEIGHTS))   # phát hiện phương tiện (pretrained)
plate_model = YOLO(str(MODELS / "plate.pt"))          # phát hiện biển số (đã train)


def make_ocr():
    """Khởi tạo PaddleOCR trên CPU. Thử bật MKLDNN trước, lỗi thì tắt đi (một số bản Paddle lỗi oneDNN)."""
    warm = np.full((64, 256, 3), 255, np.uint8)  # ảnh trắng để chạy thử ngay khi khởi động
    last_err = None
    for mkldnn in (True, False):
        try:
            engine = PaddleOCR(
                lang="en", device="cpu", enable_mkldnn=mkldnn,
                use_doc_orientation_classify=False,  # biển số không cần xoay/nắn trang
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
            engine.predict(warm)
            print(f"[OCR] PaddleOCR sẵn sàng (enable_mkldnn={mkldnn})")
            return engine
        except Exception as e:
            last_err = e
            print(f"[OCR] enable_mkldnn={mkldnn} bị lỗi: {e}")
    raise RuntimeError(f"Không khởi tạo được PaddleOCR: {last_err}")


ocr = make_ocr()


def ocr_read(img):
    """Chạy PaddleOCR trên ảnh xám hoặc BGR. Trả về [(4 điểm, text, độ tin cậy)]."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    items = []
    for res in ocr.predict(img):
        for poly, text, score in zip(res["rec_polys"], res["rec_texts"], res["rec_scores"]):
            items.append((np.asarray(poly).tolist(), text, float(score)))
    return items


# Chuẩn hóa chuỗi biển số theo cấu trúc biển VN
DIGIT_FIX = {
    "O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2",
    "S": "5", "B": "8", "G": "6", "T": "7", "A": "4"
}
LETTER_FIX = {"0": "D", "8": "B", "5": "S", "6": "G", "2": "Z", "4": "A", "1": "L"}


def to_digits(s):
    return "".join(DIGIT_FIX.get(c, c) for c in s)


def normalize_plate(lines):
    """Chuẩn hóa theo cấu trúc biển số VN: 2 số + 1 chữ + (số/chữ) + dãy số."""
    lines = [re.sub(r"[^A-Z0-9]", "", l.upper()) for l in lines]
    lines = [l for l in lines if l]
    if not lines:
        return ""
    head, tail = lines[0], "".join(lines[1:])
    if len(head) < 3:
        return head + tail
    letter = LETTER_FIX.get(head[2], head[2])
    if tail:  # biển 2 dòng (xe máy)
        head = to_digits(head[:2]) + letter + head[3:]
        tail = to_digits(tail)
    else:     # biển 1 dòng (ô tô)
        head = to_digits(head[:2]) + letter + to_digits(head[3:])
    return head + tail


# Đọc biển số bằng OCR
def group_lines(results):
    """Gom kết quả OCR thành các dòng. Trả về (list text từng dòng, conf trung bình)."""
    if not results:
        return [], 0.0
    items = []
    for pts, text, conf in results:
        ys = [p[1] for p in pts]
        xs = [p[0] for p in pts]
        items.append({
            "cy": sum(ys) / len(ys), "x": min(xs), "h": max(ys) - min(ys),
            "text": text, "conf": conf
        })
    items.sort(key=lambda i: i["cy"])
    tol = 0.6 * sum(i["h"] for i in items) / len(items)
    lines, current = [], [items[0]]
    for it in items[1:]:
        if abs(it["cy"] - current[-1]["cy"]) <= tol:
            current.append(it)
        else:
            lines.append(current)
            current = [it]
    lines.append(current)
    texts = ["".join(i["text"] for i in sorted(l, key=lambda i: i["x"])) for l in lines]
    return texts, sum(i["conf"] for i in items) / len(items)


def save_debug_crop(name, tight, used, straightened):
    """Lưu ảnh cắt sát (trái) và ảnh thực sự đưa vào OCR (phải) để kiểm tra bằng mắt."""
    try:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        hh = 140

        def fit_h(im):
            return cv2.resize(
                im, (max(1, int(im.shape[1] * hh / im.shape[0])), hh),
                interpolation=cv2.INTER_CUBIC
            )

        a, b = fit_h(tight), fit_h(used)
        gap = np.full((hh, 8, 3), 255, np.uint8)
        cv2.imwrite(str(DEBUG_DIR / f"{name}.png"), np.hstack([a, gap, b]))
        print(f"[DESKEW] {name}: {'ĐÃ nắn thẳng' if straightened else 'giữ nguyên (không nghiêng / không nắn được)'}")
    except Exception as e:
        print(f"[DESKEW] không lưu được ảnh debug: {e}")


def read_plate(crop, crop_pad=None, debug_name=None):
    """
    Ảnh cắt biển số -> (chuỗi ký tự, độ tin cậy).
    crop: ảnh cắt sát khung YOLO. crop_pad: ảnh cắt rộng hơn một chút, dùng để nắn thẳng biển nghiêng.
    Nếu nắn được thì OCR trên ảnh đã nắn, không thì OCR trên ảnh cắt sát như trước.
    Thử 2 kiểu tiền xử lý. Ưu tiên kết quả đúng định dạng biển VN, rồi mới xét độ tin cậy.
    """
    used, straightened = crop, False
    if crop_pad is not None and crop_pad.size > 0:
        warped, straightened = deskew_plate(crop_pad)
        if straightened:
            used = warped
    if debug_name:
        save_debug_crop(debug_name, crop, used, straightened)

    gray = cv2.cvtColor(used, cv2.COLOR_BGR2GRAY)
    # Biển càng nhỏ càng phóng to nhiều (đưa chiều rộng về khoảng 300 px)
    s = min(max(300 / max(gray.shape[1], 1), 2.0), 8.0)

    # Biến thể 1: phóng to, không xử lý thêm
    v1 = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    # Biến thể 2: phóng to hơn + tăng tương phản CLAHE
    big = cv2.resize(gray, None, fx=s * 1.5, fy=s * 1.5, interpolation=cv2.INTER_CUBIC)
    v2 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(big)

    reads = []  # [(text, conf)] của các biến thể cho ra biển hợp lệ
    fallback = ("", 0.0)
    for v in (v1, v2):
        texts, conf = group_lines(ocr_read(v))
        text = normalize_plate(texts)
        if not text:
            continue
        if PLATE_RE.match(text):
            reads.append((text, conf))
        elif conf > fallback[1]:
            fallback = (text, conf)

    if not reads:
        return fallback  # không biến thể nào hợp lệ: để bước sau loại

    best = max(reads, key=lambda r: r[1])
    # Conf của PaddleOCR hay báo ~100% cả khi đọc sai. Hai biến thể đọc ra hai chuỗi khác nhau
    # là dấu hiệu rõ nhất của việc đọc không chắc: vẫn giữ kết quả nhưng hạ độ tin cậy xuống.
    if len({t for t, _ in reads}) > 1:
        return best[0], min(best[1], DISAGREE_CONF)
    return best


# Hàm hình học & lọc khung trùng
def box_area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def center_inside(plate_box, veh_box):
    cx, cy = (plate_box[0] + plate_box[2]) / 2, (plate_box[1] + plate_box[3]) / 2
    return veh_box[0] <= cx <= veh_box[2] and veh_box[1] <= cy <= veh_box[3]


def filter_nested_vehicles(vehicles, ios_thresh=NESTED_IOS_THRESH):
    """
    Loại bỏ các khung phương tiện trùng lặp dạng khung con nằm gọn trong khung mẹ
    (ví dụ: YOLO bắt 1 khung bao cả người lái + xe và 1 khung con chỉ bao thân xe máy).
    Ưu tiên giữ khung có độ tin cậy cao hơn.
    """
    vehicles = sorted(vehicles, key=lambda v: -v["conf"])
    kept = []
    for v in vehicles:
        b1 = v["box"]
        a1 = box_area(b1)
        is_dup = False
        for k in kept:
            if v["type"] != k["type"]:
                continue
            b2 = k["box"]
            a2 = box_area(b2)
            ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
            ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            min_area = min(a1, a2)
            if min_area > 0 and (inter / min_area) >= ios_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append(v)
    return kept


# Xử lý một khung hình
def process_frame(frame, max_ocr=None):
    """
    Trả về (ảnh đã vẽ khung, danh sách [{type, plate, conf, plate_conf, layout}]).
    Các bước:
      1. Phát hiện phương tiện & khử các khung lồng nhau.
      2. Quét biển số trên CẢ ảnh (bắt được cả ảnh cận cảnh không thấy rõ xe).
      3. Gán mỗi biển cho xe nhỏ nhất chứa tâm biển, mỗi xe tối đa một biển.
      4. Xe nào chưa có biển thì quét lại trong vùng xe (phóng to nên bắt biển nhỏ).
      5. OCR biển đủ lớn, chỉ giữ kết quả tin cậy và đúng định dạng biển VN (có log lý do loại).
    """
    h_img, w_img = frame.shape[:2]
    out = frame.copy()

    # 1. Phương tiện
    res = vehicle_model(
        frame, classes=list(VEHICLES), conf=VEHICLE_CONF, iou=0.45,
        imgsz=IMGSZ, verbose=False
    )[0]
    vehicles = []
    for b in res.boxes:
        box = tuple(map(int, b.xyxy[0]))
        vehicles.append({
            "box": box, "type": VEHICLES[int(b.cls)],
            "conf": float(b.conf), "plate": None
        })
    vehicles = filter_nested_vehicles(vehicles)

    # 2. Biển số trên cả ảnh, loại các khung trùng nhau
    r = plate_model(frame, conf=0.25, imgsz=PLATE_IMGSZ, verbose=False)[0]
    cands = sorted(
        ((tuple(map(int, b.xyxy[0])), float(b.conf)) for b in r.boxes),
        key=lambda c: -c[1]
    )
    plates = []
    for box, conf in cands:
        if all(box_iou(box, p["box"]) < 0.3 for p in plates):
            plates.append({"box": box, "conf": conf, "owned": False})

    # 3. Gán biển cho xe
    for p in plates:
        owners = [v for v in vehicles if v["plate"] is None and center_inside(p["box"], v["box"])]
        if owners:
            min(owners, key=lambda v: box_area(v["box"]))["plate"] = p
            p["owned"] = True

    # 4. Xe chưa có biển: quét lại trong vùng xe
    for v in vehicles:
        if v["plate"] is not None:
            continue
        x1, y1, x2, y2 = v["box"]
        roi = frame[max(y1, 0):y2, max(x1, 0):x2]
        if roi.size == 0:
            continue
        pr = plate_model(roi, conf=0.25, verbose=False)[0]
        if len(pr.boxes) == 0:
            continue
        best = max(pr.boxes, key=lambda x: float(x.conf))
        px1, py1, px2, py2 = map(int, best.xyxy[0])
        box = (max(x1, 0) + px1, max(y1, 0) + py1, max(x1, 0) + px2, max(y1, 0) + py2)
        if any(box_iou(box, p["box"]) >= 0.3 for p in plates):
            continue  # biển này đã thuộc về xe khác
        p = {"box": box, "conf": float(best.conf), "owned": True}
        plates.append(p)
        v["plate"] = p

    # 5. OCR biển đủ lớn (biển lớn nhất trước), chỉ giữ kết quả hợp lệ
    ocr_done = 0
    for p in sorted(plates, key=lambda p: -box_area(p["box"])):
        x1, y1, x2, y2 = p["box"]
        w, h = x2 - x1, y2 - y1
        p["text"], p["layout"], p["ocr_conf"] = "", "", 0.0
        text, conf, reason = "", 0.0, ""
        if w < MIN_PLATE_W or h < MIN_PLATE_H:
            reason = "BỎ: quá nhỏ"
        elif ocr_done >= (MAX_OCR_PLATES if max_ocr is None else max_ocr):
            reason = "BỎ: vượt giới hạn số biển OCR"
        else:
            crop = frame[max(y1, 0):min(y2, h_img), max(x1, 0):min(x2, w_img)]
            if crop.size == 0:
                reason = "BỎ: vùng cắt rỗng"
            else:
                mx, my = int(PLATE_MARGIN * w), int(PLATE_MARGIN * h)
                crop_pad = frame[
                    max(y1 - my, 0):min(y2 + my, h_img),
                    max(x1 - mx, 0):min(x2 + mx, w_img)
                ]
                name = f"plate_{ocr_done:02d}" if DEBUG_PLATES else None
                ocr_done += 1
                text, conf = read_plate(crop, crop_pad, debug_name=name)
                if not text:
                    reason = "BỎ: OCR không đọc được gì"
                elif conf < MIN_OCR_CONF:
                    reason = "BỎ: độ tin cậy OCR thấp"
                elif not PLATE_RE.match(text):
                    reason = "BỎ: sai định dạng biển VN"
                else:
                    p["text"] = text
                    p["ocr_conf"] = conf
                    # Biển vuông (cao gần bằng rộng) = 2 dòng, biển dài = 1 dòng
                    p["layout"] = "two" if w / max(h, 1) < 2.5 else "one"
                    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    reason = "NHẬN"
        if DEBUG_PLATES:
            print(f"[PLATE] {w}x{h}px  text='{text}'  conf={conf:.2f}  -> {reason}")

    # Vẽ và tổng hợp kết quả
    found = []
    for v in vehicles:
        x1, y1, x2, y2 = v["box"]
        p = v["plate"]
        text = p["text"] if p else ""
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            out, f'{v["type"]} {text}'.strip(), (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )
        found.append({
            "type": v["type"], "plate": text, "conf": round(v["conf"], 2),
            "plate_conf": round(p["ocr_conf"], 2) if text else 0.0,
            "layout": p["layout"] if text else ""
        })

    # Biển số hợp lệ nhưng không thuộc xe nào (vd ảnh chụp cận cảnh biển)
    for p in plates:
        if p["owned"] or not p["text"]:
            continue
        x1, y1, _, _ = p["box"]
        cv2.putText(
            out, p["text"], (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
        )
        found.append({
            "type": "unknown", "plate": p["text"], "conf": round(p["conf"], 2),
            "plate_conf": round(p["ocr_conf"], 2), "layout": p["layout"]
        })

    return out, found


# Demo ảnh
def detect_image(path, save_path="ketqua.jpg"):
    frame = cv2.imread(str(path))
    if frame is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    out, found = process_frame(frame)
    cv2.imwrite(save_path, out)
    for f in found:
        print(f)
    print("Đã lưu:", save_path)
    return found


if __name__ == "__main__":
    img = sys.argv[1] if len(sys.argv) > 1 else "samples/anh_test.jpg"
    detect_image(img)