"""
plate_geom.py - Nắn thẳng biển số bị nghiêng / chụp lệch góc trước khi đưa vào OCR.

Ý tưởng: ảnh cắt từ YOLO là hình chữ nhật thẳng bao quanh biển. Biển nghiêng thì bên trong
là một tứ giác. Tìm tứ giác đó (vùng sáng lớn nhất) rồi nắn về hình chữ nhật bằng
phép biến đổi phối cảnh. Nếu không tìm được tứ giác đáng tin thì trả lại ảnh gốc,
nên không bao giờ làm kết quả tệ đi vì một lần nắn sai.
"""
import math

import cv2
import numpy as np

DESKEW_MIN_DEG = 3.0       # nghiêng ít hơn mức này thì không nắn (tránh làm mờ ảnh vô ích)
MIN_BLOB_RATIO = 0.30      # vùng sáng phải chiếm ít nhất tỉ lệ này của ảnh cắt
QUAD_AREA_RANGE = (0.35, 1.25)   # diện tích tứ giác / diện tích ảnh cắt
HULL_FIT_MIN = 0.85        # vỏ lồi phải khớp với tứ giác (loại các khối hình dạng lạ)
ASPECT_CHANGE_MAX = 1.8    # tỉ lệ rộng/cao sau khi nắn không được lệch quá mức này so với ban đầu


def order_quad(pts):
    """Sắp 4 điểm theo thứ tự: trên-trái, trên-phải, dưới-phải, dưới-trái."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()          # y - x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _tilt_deg(q):
    """Độ lệch lớn nhất của 4 cạnh so với phương ngang / phương dọc."""
    tl, tr, br, bl = q
    def horiz(a, b):
        return abs(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
    def vert(a, b):
        return abs(math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])))
    return max(horiz(tl, tr), horiz(bl, br), vert(tl, bl), vert(tr, br))


def find_plate_quad(crop):
    """Trả về (tứ giác đã sắp thứ tự trong toạ độ ảnh cắt, độ nghiêng) hoặc None."""
    h, w = crop.shape[:2]
    pad = max(4, int(0.15 * min(h, w)))
    padded = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < MIN_BLOB_RATIO * h * w:
        return None

    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.02, 0.04, 0.06, 0.08):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    quad = order_quad(quad)

    quad_area = cv2.contourArea(quad.reshape(-1, 1, 2))
    if quad_area <= 0:
        return None
    hull_area = cv2.contourArea(hull)
    fit = min(hull_area, quad_area) / max(hull_area, quad_area)
    if fit < HULL_FIT_MIN:
        return None
    ratio = quad_area / float(h * w)
    if not (QUAD_AREA_RANGE[0] <= ratio <= QUAD_AREA_RANGE[1]):
        return None

    quad = quad - pad      # về toạ độ ảnh cắt gốc (có thể hơi âm / vượt biên)
    return quad, _tilt_deg(quad), pad


def deskew_plate(crop):
    """
    Ảnh cắt biển số (BGR) -> (ảnh đã nắn thẳng, True) hoặc (ảnh gốc, False) nếu không cần / không nắn được.
    """
    h, w = crop.shape[:2]
    if min(h, w) < 16:
        return crop, False
    found = find_plate_quad(crop)
    if found is None:
        return crop, False
    quad, tilt, pad = found
    if tilt < DESKEW_MIN_DEG:
        return crop, False

    tl, tr, br, bl = quad
    W = int(round(max(_dist(tl, tr), _dist(bl, br))))
    H = int(round(max(_dist(tl, bl), _dist(tr, br))))
    if W < 12 or H < 12:
        return crop, False
    change = (W / H) / (w / h)
    if change > ASPECT_CHANGE_MAX or change < 1 / ASPECT_CHANGE_MAX:
        return crop, False

    padded = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    src = quad + pad
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src.astype(np.float32), dst)
    warped = cv2.warpPerspective(padded, M, (W, H), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    return warped, True