"""
features.py - Trích rút đặc trưng ảnh món ăn: MÀU SẮC, KẾT CẤU BỀ MẶT, HÌNH DẠNG & BỐ CỤC.

Mỗi ảnh -> 1 dict gồm 3 nhóm đặc trưng (đúng 3 bộ thuộc tính trong báo cáo mục II):
  color   : hsv_hist (256), dominant (k x [L,a,b,tỉ lệ]), moments (9)
  texture : lbp (10), glcm (5), edge_hist (8), edge_density (1)
  shape   : scalars (area_ratio, perimeter, aspect_ratio, circularity, solidity),
            hu (7), layout (radial 3 vòng x [H,S,V] = 9)
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

IMG_SIZE = 256
CENTER_CROP_RATIO = 0.78   # Cắt lấy 78% vùng trung tâm để loại bỏ nhiễu nền & 4 góc
CIRCLE_MASK_RADIUS = int(IMG_SIZE * 0.45)  # Mặt nạ tròn loại bỏ viền đĩa & góc ảnh

# --------------------------------------------------------------------------
# 0. Tiền xử lý: đọc ảnh, center crop, đưa về 256x256, tách mặt nạ (mask) vùng món ăn
# --------------------------------------------------------------------------

def preprocess_image(img: np.ndarray, crop_ratio: float = CENTER_CROP_RATIO) -> np.ndarray:
    """Chuẩn hoá kênh màu, Center Crop lấy vùng giữa và resize về 256x256 BGR uint8."""
    if img is None:
        raise ValueError("Ảnh rỗng hoặc không hợp lệ")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    h, w = img.shape[:2]
    if 0 < crop_ratio < 1.0 and min(h, w) >= 32:
        ch, cw = int(h * crop_ratio), int(w * crop_ratio)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        img = img[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def load_image(path: str) -> np.ndarray:
    """Đọc ảnh (hỗ trợ đường dẫn Unicode, PNG có alpha) -> BGR 256x256 uint8 đã Center Crop."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    return preprocess_image(img)


def load_image_bytes(raw: bytes) -> np.ndarray:
    """Đọc ảnh từ bytes (dùng cho Streamlit upload) với cùng pipeline tiền xử lý."""
    data = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Không giải mã được ảnh tải lên")
    return preprocess_image(img)


def _circular_mask(size: int = IMG_SIZE, radius: int = CIRCLE_MASK_RADIUS) -> np.ndarray:
    """Tạo mặt nạ hình tròn ở trung tâm (uint8 0/255) để loại bỏ 4 góc và viền đĩa."""
    cmask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(cmask, (size // 2, size // 2), radius, 255, thickness=-1)
    return cmask


def segment_food(bgr: np.ndarray) -> np.ndarray:
    """Mặt nạ nhị phân (uint8 0/255) của vùng món ăn bên trong mặt nạ tròn.
    Ước lượng màu nền từ vùng viền ngoài mặt nạ tròn, tách điểm ảnh khác nền,
    làm sạch bằng morphology và giao với mặt nạ hình tròn trung tâm."""
    cmask = _circular_mask()
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    outer = lab[cmask == 0]
    if len(outer) == 0:
        outer = np.concatenate([lab[:4].reshape(-1, 3), lab[-4:].reshape(-1, 3),
                                lab[:, :4].reshape(-1, 3), lab[:, -4:].reshape(-1, 3)])
    bg = np.median(outer, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    mask = ((dist > 12) & (cmask > 0)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = ((labels == largest) * 255).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if cnts:
        cv2.drawContours(filled, cnts, -1, 255, thickness=-1)
    filled = cv2.bitwise_and(filled, cmask)
    # Loại bỏ màu đĩa/bát trung tính (trắng, xám, đen, xanh đậm) ở vòng ngoài của mặt nạ tròn
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    rr = np.hypot(xx - IMG_SIZE / 2, yy - IMG_SIZE / 2)
    ring = (filled > 0) & (rr >= 0.34 * IMG_SIZE) & (rr <= 0.45 * IMG_SIZE)
    if ring.sum() > 200:
        plate = np.median(lab[ring], axis=0)
        chroma = float(np.hypot(plate[1] - 128.0, plate[2] - 128.0))
        if chroma < 28.0:
            pdist = np.linalg.norm(lab - plate, axis=2)
            no_plate = filled.copy()
            no_plate[pdist < 22.0] = 0
            no_plate = cv2.morphologyEx(no_plate, cv2.MORPH_OPEN, k, iterations=1)
            no_plate = cv2.morphologyEx(no_plate, cv2.MORPH_CLOSE, k, iterations=2)
            if no_plate.sum() / 255 >= 0.10 * (cmask.sum() / 255):
                filled = no_plate
    # nếu tách thất bại (mask quá nhỏ) -> dùng mặt nạ hình tròn trung tâm
    if filled.sum() / 255 < 0.05 * IMG_SIZE * IMG_SIZE:
        return cmask
    return filled


# --------------------------------------------------------------------------
# 1. MÀU SẮC
# --------------------------------------------------------------------------
H_BINS, S_BINS, V_BINS = 16, 4, 4          # 16*4*4 = 256 bin
N_DOMINANT = 3


def color_features(bgr: np.ndarray, mask: np.ndarray) -> dict:
    m = mask > 0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Histogram màu HSV 3 chiều trong vùng món ăn (H: 0-179, S/V: 0-255)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, [H_BINS, S_BINS, V_BINS],
                        [0, 180, 0, 256, 0, 256]).flatten()
    hist = hist / max(hist.sum(), 1e-9)

    # Màu chủ đạo: k-means trong không gian Lab (khoảng cách màu gần cảm nhận người)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[m].astype(np.float32)
    if len(lab) > 4000:                      # lấy mẫu cho nhanh, kết quả ổn định
        idx = np.random.RandomState(0).choice(len(lab), 4000, replace=False)
        lab_s = lab[idx]
    else:
        lab_s = lab
    k = min(N_DOMINANT, len(lab_s))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(0)
    _, lbl, centers = cv2.kmeans(lab_s, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    ratio = np.bincount(lbl.flatten(), minlength=k) / len(lbl)
    order = np.argsort(-ratio)               # sắp theo tỉ lệ giảm dần
    dom = np.zeros((N_DOMINANT, 4), np.float32)
    for i, j in enumerate(order):
        dom[i] = [*centers[j], ratio[j]]
    # Moment màu (mean, std, skewness) của kênh H(vòng, dùng sin/cos không cần -> dùng trực tiếp), S, V
    mom = []
    for ch in range(3):
        v = hsv[:, :, ch][m].astype(np.float64)
        mu, sd = v.mean(), v.std()
        sk = np.cbrt(np.mean((v - mu) ** 3))
        mom += [mu / (180 if ch == 0 else 255), sd / (180 if ch == 0 else 255), sk / (180 if ch == 0 else 255)]
    return {"hsv_hist": hist.astype(np.float32), "dominant": dom, "moments": np.array(mom, np.float32)}


# --------------------------------------------------------------------------
# 2. KẾT CẤU BỀ MẶT
# --------------------------------------------------------------------------
LBP_P, LBP_R = 8, 1


def texture_features(bgr: np.ndarray, mask: np.ndarray) -> dict:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    m = mask > 0
    # Co mặt nạ vài pixel để tránh viền đĩa/bát làm nhiễu kết cấu
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    if inner.sum() < 500:
        inner = m

    # (a) LBP đồng nhất (uniform, P=8,R=1 -> 10 bin): mô tả vi cấu trúc hạt/sợi/sần
    lbp = local_binary_pattern(gray, LBP_P, LBP_R, method="uniform")
    lbp_hist = np.bincount(lbp[inner].astype(int), minlength=LBP_P + 2).astype(np.float64)
    lbp_hist /= max(lbp_hist.sum(), 1e-9)

    # (b) GLCM (15 mức xám 1..15 cho vùng món ăn, bỏ qua nền 0 để không nhiễu cặp nền-nền/viền)
    g16 = np.where(inner, (gray.astype(np.uint16) * 14 // 255) + 1, 0).astype(np.uint8)
    ys, xs = np.where(inner)
    crop = g16[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    glcm = graycomatrix(crop, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=16, symmetric=True, normed=False).astype(np.float64)
    glcm[0, :, :, :] = 0.0
    glcm[:, 0, :, :] = 0.0
    glcm_sum = glcm.sum(axis=(0, 1), keepdims=True)
    glcm = np.where(glcm_sum > 0, glcm / np.maximum(glcm_sum, 1e-9), 0.0)
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
    glcm_vec = np.array([graycoprops(glcm, p).mean() for p in props], np.float32)
    glcm_vec[0] /= 196.0        # contrast tối đa (15-1)^2 = 196
    glcm_vec[1] /= 14.0         # dissimilarity tối đa 15-1 = 14

    # (c) Histogram hướng cạnh (8 hướng, trọng số theo độ lớn gradient): sợi mì/bún => hướng đa dạng
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi)       # 0..pi (cạnh không phân biệt chiều)
    b = np.minimum((ang / np.pi * 8).astype(int), 7)
    eh = np.bincount(b[inner], weights=mag[inner], minlength=8)
    eh = eh / max(eh.sum(), 1e-9)
    edge_density = float((mag[inner] > 80).mean())   # tỉ lệ điểm ảnh là cạnh mạnh (độ "sần")
    return {"lbp": lbp_hist.astype(np.float32), "glcm": glcm_vec,
            "edge_hist": eh.astype(np.float32), "edge_density": np.float32(edge_density)}


# --------------------------------------------------------------------------
# 3. HÌNH DẠNG & BỐ CỤC
# --------------------------------------------------------------------------

def shape_features(bgr: np.ndarray, mask: np.ndarray) -> dict:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    x, y, w, h = cv2.boundingRect(c)
    hull = cv2.convexHull(c)
    hull_area = max(cv2.contourArea(hull), 1e-9)
    circularity = float(4 * np.pi * area / max(peri ** 2, 1e-9))
    scalars = np.array([
        area / (IMG_SIZE * IMG_SIZE),         # diện tích món/ảnh
        peri / (4 * IMG_SIZE),                # chu vi chuẩn hoá
        w / max(h, 1),                        # tỉ lệ rộng/cao
        min(circularity, 1.0),                # độ tròn
        area / hull_area,                     # độ đặc (solidity)
    ], np.float32)
    hu = cv2.HuMoments(cv2.moments(c)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)     # log-scale cho Hu moments
    hu = np.clip(hu, 0, 20).astype(np.float32) / 20.0

    # Bố cục: màu trung bình HSV theo 3 vòng đồng tâm quanh trọng tâm (tâm / giữa / rìa)
    M = cv2.moments(mask, binaryImage=True)
    cx, cy = (M["m10"] / M["m00"], M["m01"] / M["m00"]) if M["m00"] > 0 else (IMG_SIZE / 2, IMG_SIZE / 2)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    r = np.hypot(xx - cx, yy - cy)
    rmax = max(r[mask > 0].max(), 1.0)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    layout = []
    edges = [0, 1 / 3, 2 / 3, 1.0001]
    for i in range(3):
        ring = (mask > 0) & (r >= edges[i] * rmax) & (r < edges[i + 1] * rmax)
        if ring.sum() == 0:
            layout += [0, 0, 0]
        else:
            layout += [hsv[:, :, 0][ring].mean() / 180, hsv[:, :, 1][ring].mean() / 255,
                       hsv[:, :, 2][ring].mean() / 255]
    return {"scalars": scalars, "hu": hu, "layout": np.array(layout, np.float32)}


# --------------------------------------------------------------------------
def extract_all(path_or_bgr) -> dict:
    """Trả về dict: {'bgr','mask','color','texture','shape'}"""
    bgr = load_image(path_or_bgr) if isinstance(path_or_bgr, str) else path_or_bgr
    mask = segment_food(bgr)
    return {"bgr": bgr, "mask": mask,
            "color": color_features(bgr, mask),
            "texture": texture_features(bgr, mask),
            "shape": shape_features(bgr, mask)}
