"""search.py - Độ đo tương đồng & truy vấn top-K.

Khoảng cách tổng  D = w_color*d_color + w_texture*d_texture + w_shape*d_shape
mỗi d_group là trung bình có trọng số của các khoảng cách thành phần; mỗi khoảng cách thành phần
được chia cho giá trị trung bình của nó trên toàn CSDL (để các độ đo cùng thang).
Độ tương đồng  sim = 1 / (1 + D)  (thuộc (0,1], càng lớn càng giống).
"""
import numpy as np

SUBS = {  # nhóm -> {độ đo thành phần: trọng số trong nhóm}
    "color":   {"hsv_hist": 0.7, "dominant": 0.2, "moments": 0.1},
    "texture": {"lbp": 0.5, "glcm": 0.5, "edge_hist": 0.0},
    "shape":   {"shape_sc": 0.0, "hu": 0.0, "layout": 1.0},
}
DEFAULT_W = {"color": 0.5, "texture": 0.4, "shape": 0.1}
FEATS = ["hsv_hist", "dominant", "moments", "lbp", "glcm", "edge_hist", "shape_sc", "hu", "layout"]
HIST_FEATS = {"hsv_hist", "lbp", "edge_hist"}
VEC_FEATS = ["moments", "glcm", "shape_sc", "hu", "layout"]
EPS = 1e-9


def query_from_features(f: dict) -> dict:
    """Chuyển kết quả features.extract_all() về cùng dạng mảng như CSDL."""
    c, t, s = f["color"], f["texture"], f["shape"]
    return {"hsv_hist": c["hsv_hist"].astype(float), "dominant": c["dominant"].astype(float),
            "moments": c["moments"].astype(float), "lbp": t["lbp"].astype(float),
            "glcm": np.append(t["glcm"], t["edge_density"]).astype(float),
            "edge_hist": t["edge_hist"].astype(float), "shape_sc": s["scalars"].astype(float),
            "hu": s["hu"].astype(float), "layout": s["layout"].astype(float)}


class Engine:
    def __init__(self, data: dict):
        self.D = data
        self.n = len(data["ids"])
        # Robust Scaling (IQR, fallback std nếu IQR=0) cho từng chiều đặc trưng dạng vector
        self.sd = {}
        for k in VEC_FEATS:
            q25, q75 = np.percentile(data[k], [25, 75], axis=0)
            iqr = q75 - q25
            std = data[k].std(axis=0)
            self.sd[k] = np.maximum(np.where(iqr > 1e-6, iqr, std), 1e-6)
        self.scale_d = {k: 1.0 for k in FEATS}
        self.scale_d = self._calc_robust_scales()
        self.mean_d = self.scale_d  # giữ tương thích với build_db.py

    # ---- các khoảng cách thành phần: 1 truy vấn vs toàn bộ CSDL -> mảng N ----
    def sub_dists(self, q: dict, norm=True) -> dict:
        D = self.D
        out = {}
        out["hsv_hist"] = 1.0 - np.minimum(D["hsv_hist"], q["hsv_hist"]).sum(1)            # 1 - giao histogram
        out["dominant"] = self._dominant_dist(q["dominant"])
        for k in VEC_FEATS:                                                                  # Euclid trên dữ liệu đã Robust Scale
            out[k] = np.linalg.norm((D[k] - q[k]) / self.sd[k], axis=1)
        a, b = D["lbp"], q["lbp"]
        out["lbp"] = 0.5 * (((a - b) ** 2) / (a + b + EPS)).sum(1)                          # chi-bình phương
        out["edge_hist"] = 0.5 * np.abs(D["edge_hist"] - q["edge_hist"]).sum(1)             # L1/2
        if norm:
            out = {k: v / self.scale_d[k] for k, v in out.items()}
        return out

    def _dominant_dist(self, qd):
        """Khoảng cách màu chủ đạo (đối xứng): trung bình có trọng số tỉ lệ màu của khoảng cách Lab gần nhất."""
        Dd = self.D["dominant"]                       # N x 3 x 4
        dist = np.linalg.norm(Dd[:, :, None, :3] - qd[None, None, :, :3], axis=3)   # N x 3(db) x 3(q)
        d_q = (dist.min(axis=1) * qd[None, :, 3]).sum(1)               # mỗi màu của q -> màu db gần nhất
        d_d = (dist.min(axis=2) * Dd[:, :, 3]).sum(1)                  # mỗi màu db -> màu q gần nhất
        return 0.5 * (d_q + d_d) / 100.0

    def _calc_robust_scales(self):
        """Chuẩn hoá khoảng cách bằng IQR (Q75 - Q25) trên toàn CSDL để chống nhiễu ngoại lai."""
        mats = {k: [] for k in FEATS}
        for i in range(self.n):
            q = {k: self.D[k][i] for k in FEATS}
            sd = self.sub_dists(q, norm=False)
            for k in FEATS:
                mask = np.ones(self.n, dtype=bool)
                mask[i] = False
                mats[k].append(sd[k][mask])
        scales = {}
        for k in FEATS:
            vals = np.concatenate(mats[k])
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            iqr = float(q75 - q25)
            scales[k] = max(iqr, float(med) * 0.5, EPS)
        return scales

    # ---- gộp ----
    def combine(self, sd: dict, w=None, sub_w=None):
        w = w or DEFAULT_W
        sub_w = sub_w or SUBS
        groups = {}
        for g, subs in sub_w.items():
            tot = sum(subs.values())
            groups[g] = sum(sd[k] * v for k, v in subs.items()) / tot
        D = sum(w[g] * groups[g] for g in groups) / max(sum(w.values()), EPS)
        return D, groups

    def search(self, q: dict, k=5, w=None, exclude_id=None):
        sd = self.sub_dists(q)
        D, groups = self.combine(sd, w)
        if exclude_id is not None:
            D = D.copy(); D[self.D["ids"] == exclude_id] = np.inf
        order = np.argsort(D)[:k]
        res = []
        for r, i in enumerate(order, 1):
            res.append({"rank": r, "index": int(i), "image_id": int(self.D["ids"][i]), "dish": self.D["dish"][i],
                        "path": self.D["path"][i], "distance": float(D[i]), "similarity": float(1 / (1 + D[i])),
                        "group": {g: float(groups[g][i]) for g in groups},
                        "sub": {kk: float(sd[kk][i]) for kk in FEATS}})
        return res

    def relevance_feedback(self, q: dict, rel_indices: list[int], irrel_indices: list[int],
                           w=None, k=5, exclude_id=None, alpha=1.0, beta=0.75, gamma=0.25):
        """Phản hồi liên quan (Rocchio + tự động điều chỉnh trọng số nhóm theo ảnh Đúng/Sai)."""
        w_base = dict(w or DEFAULT_W)
        q_new = {kk: q[kk].copy() for kk in FEATS}
        if not rel_indices and not irrel_indices:
            return self.search(q_new, k=k, w=w_base, exclude_id=exclude_id), q_new, w_base

        # 1) Cập nhật vector truy vấn theo công thức Rocchio
        for kk in HIST_FEATS | set(VEC_FEATS):
            vec = alpha * q[kk]
            if rel_indices:
                vec = vec + beta * self.D[kk][rel_indices].mean(axis=0)
            if irrel_indices:
                vec = vec - gamma * self.D[kk][irrel_indices].mean(axis=0)
            if kk in HIST_FEATS:
                vec = np.clip(vec, 0.0, None)
                s = vec.sum()
                if s > EPS:
                    vec = vec / s
            q_new[kk] = vec

        # 2) Điều chỉnh trọng số nhóm đặc trưng: tăng trọng số nhóm phân biệt tốt giữa Đúng và Sai
        sd_orig = self.sub_dists(q)
        _, groups_orig = self.combine(sd_orig, w_base)
        w_new = {}
        for g in groups_orig:
            d_rel = float(groups_orig[g][rel_indices].mean()) if rel_indices else 1.0
            d_irrel = float(groups_orig[g][irrel_indices].mean()) if irrel_indices else float(np.median(groups_orig[g]))
            ratio = np.clip((d_irrel + 0.1) / (d_rel + 0.1), 0.5, 2.5)
            w_new[g] = w_base[g] * float(ratio)
        tot_w = max(sum(w_new.values()), EPS)
        w_new = {g: round(v / tot_w, 4) for g, v in w_new.items()}

        res = self.search(q_new, k=k, w=w_new, exclude_id=exclude_id)
        return res, q_new, w_new
