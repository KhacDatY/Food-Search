"""app.py - Demo hệ thống tìm kiếm ảnh món ăn tương đồng.  Chạy:  streamlit run app.py"""
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from db import DB
from features import extract_all, load_image_bytes
from search import Engine, query_from_features, DEFAULT_W, FEATS

st.set_page_config(page_title="Tìm kiếm ảnh món ăn", layout="wide")
DATA_DIR = os.environ.get("FOOD_DATA", "data")


@st.cache_resource
def get_engine():
    return Engine(DB().load_all())


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def lab2rgb(lab):
    px = np.uint8([[np.clip(lab[:3], 0, 255)]])
    return cv2.cvtColor(px, cv2.COLOR_LAB2RGB)[0, 0] / 255.0


st.title("🍜 Hệ CSDL đa phương tiện – Tìm kiếm ảnh món ăn tương đồng")
eng = get_engine()
tab1, tab2 = st.tabs(["🔎 Tìm kiếm", "🗄️ CSDL đặc trưng"])

with st.sidebar:
    st.header("Trọng số nhóm đặc trưng")
    wc = st.slider("Màu sắc", 0.0, 1.0, DEFAULT_W["color"], 0.05)
    wt = st.slider("Kết cấu bề mặt", 0.0, 1.0, DEFAULT_W["texture"], 0.05)
    ws = st.slider("Hình dạng & bố cục", 0.0, 1.0, DEFAULT_W["shape"], 0.05)
    k = st.slider("Số ảnh trả về", 1, 10, 5)
    st.caption(f"CSDL: {eng.n} ảnh, {len(set(eng.D['dish']))} món")
    if st.button("🔄 Nạp lại CSDL (xoá cache)"):
        st.cache_resource.clear()
        st.rerun()
W = {"color": wc, "texture": wt, "shape": ws}

with tab1:
    up = st.file_uploader("Tải ảnh món ăn truy vấn (jpg/png)", type=["jpg", "jpeg", "png"])
    pick = None
    if up is None:
        pick = st.selectbox("…hoặc chọn một ảnh có sẵn trong CSDL làm truy vấn", [""] + list(eng.D["path"]))
    if sum(W.values()) == 0:
        st.warning("Cần ít nhất một trọng số > 0")
    elif up is not None or pick:
        if up is not None:
            raw_bytes = up.read()
            arr = load_image_bytes(raw_bytes)
            f = extract_all(arr); excl = None
            query_key = f"up_{up.name}_{len(raw_bytes)}"
        else:
            f = extract_all(os.path.join(DATA_DIR, pick)); excl = int(eng.D["ids"][list(eng.D["path"]).index(pick)])
            query_key = f"pick_{pick}"
        q = query_from_features(f)

        # Quản lý trạng thái Relevance Feedback theo từng ảnh truy vấn
        if st.session_state.get("rf_query_key") != query_key:
            st.session_state["rf_query_key"] = query_key
            st.session_state["rf_q"] = None
            st.session_state["rf_w"] = None
            st.session_state["rf_round"] = 0

        st.subheader("1. Ảnh truy vấn & tiền xử lý")
        c1, c2, c3 = st.columns(3)
        c1.image(rgb(f["bgr"]), caption="Ảnh 256×256", use_container_width=True)
        c2.image(f["mask"], caption="Mặt nạ vùng món ăn", use_container_width=True)
        c3.image(rgb(cv2.bitwise_and(f["bgr"], f["bgr"], mask=f["mask"])), caption="Vùng được trích đặc trưng", use_container_width=True)

        st.subheader("2. Kết quả trung gian: đặc trưng của ảnh truy vấn")
        a, b, c = st.columns(3)
        with a:
            st.markdown("**Màu sắc**")
            h = f["color"]["hsv_hist"]
            fig, ax = plt.subplots(figsize=(4, 2)); ax.bar(range(256), h, width=1); ax.set_title("Histogram HSV (256 bin)", fontsize=9); st.pyplot(fig)
            dom = f["color"]["dominant"]
            fig, ax = plt.subplots(figsize=(4, 0.8))
            x0 = 0
            for row in dom:
                ax.barh(0, row[3], left=x0, color=lab2rgb(row[:3])); ax.text(x0 + row[3] / 2, 0, f"{row[3]:.0%}", ha="center", va="center", fontsize=8, color="w", bbox=dict(fc="k", alpha=.4, lw=0, pad=1)); x0 += row[3]
            ax.axis("off"); ax.set_title("Màu chủ đạo (k-means, Lab)", fontsize=9); st.pyplot(fig)
            st.dataframe(pd.DataFrame([f["color"]["moments"]], columns=[f"{c}_{m}" for c in "HSV" for m in ("mean", "std", "skew")]).round(3), hide_index=True)
        with b:
            st.markdown("**Kết cấu bề mặt**")
            fig, ax = plt.subplots(figsize=(4, 2)); ax.bar(range(10), f["texture"]["lbp"]); ax.set_title("LBP uniform (10 bin)", fontsize=9); st.pyplot(fig)
            fig, ax = plt.subplots(figsize=(4, 2)); ax.bar(range(8), f["texture"]["edge_hist"]); ax.set_title("Histogram hướng cạnh (8 hướng)", fontsize=9); st.pyplot(fig)
            st.dataframe(pd.DataFrame([[*f["texture"]["glcm"], float(f["texture"]["edge_density"])]],
                         columns=["contrast", "dissim", "homog", "energy", "corr", "edge_density"]).round(4), hide_index=True)
        with c:
            st.markdown("**Hình dạng & bố cục**")
            st.dataframe(pd.DataFrame([f["shape"]["scalars"]], columns=["area_ratio", "perimeter", "aspect", "circularity", "solidity"]).round(4), hide_index=True)
            st.dataframe(pd.DataFrame([f["shape"]["hu"]], columns=[f"Hu{i+1}" for i in range(7)]).round(3), hide_index=True)
            st.dataframe(pd.DataFrame(f["shape"]["layout"].reshape(3, 3), index=["Tâm", "Giữa", "Rìa"], columns=["H", "S", "V"]).round(3))

        active_q = st.session_state["rf_q"] if st.session_state.get("rf_q") is not None else q
        active_w = st.session_state["rf_w"] if st.session_state.get("rf_w") is not None else W
        rf_round = st.session_state.get("rf_round", 0)

        st.subheader(f"3. Top-{k} ảnh giống nhất" + (f" (Vòng phản hồi #{rf_round})" if rf_round > 0 else ""))
        if rf_round > 0:
            st.info(
                f"Đã tinh chỉnh bằng **Relevance Feedback (Rocchio)** — Trọng số tự điều chỉnh: "
                f"Màu **{active_w['color']:.2f}** · Kết cấu **{active_w['texture']:.2f}** · Hình **{active_w['shape']:.2f}**"
            )
        res = eng.search(active_q, k=k, w=active_w, exclude_id=excl)
        cols = st.columns(k)
        rel_indices, irrel_indices = [], []
        for col, r in zip(cols, res):
            img = cv2.imdecode(np.fromfile(os.path.join(DATA_DIR, r["path"]), np.uint8), cv2.IMREAD_COLOR)
            col.image(rgb(img), use_container_width=True)
            col.markdown(f"**#{r['rank']} {r['dish']}**  \nsim = **{r['similarity']:.3f}**  \nD = {r['distance']:.3f}")
            col.caption(f"màu {r['group']['color']:.2f} · kết cấu {r['group']['texture']:.2f} · hình {r['group']['shape']:.2f}")
            fb = col.radio(
                "Phản hồi",
                ["Chưa chọn", "✅ Đúng", "❌ Sai"],
                key=f"fb_{query_key}_r{rf_round}_{r['image_id']}",
                horizontal=True,
            )
            if fb == "✅ Đúng":
                rel_indices.append(r["index"])
            elif fb == "❌ Sai":
                irrel_indices.append(r["index"])

        b1, b2, _ = st.columns([2, 1.5, 4])
        if b1.button("🔄 Tìm kiếm lại (Relevance Feedback)", type="primary"):
            if not rel_indices and not irrel_indices:
                st.warning("Hãy chọn ít nhất 1 ảnh Đúng hoặc Sai trước khi tìm kiếm lại.")
            else:
                _, q_new, w_new = eng.relevance_feedback(active_q, rel_indices, irrel_indices, w=active_w, k=k, exclude_id=excl)
                st.session_state["rf_q"] = q_new
                st.session_state["rf_w"] = w_new
                st.session_state["rf_round"] = rf_round + 1
                st.rerun()
        if rf_round > 0 and b2.button("↩️ Đặt lại phản hồi"):
            st.session_state["rf_q"] = None
            st.session_state["rf_w"] = None
            st.session_state["rf_round"] = 0
            st.rerun()

        st.subheader("4. Kết quả trung gian: tính độ tương đồng")
        df = pd.DataFrame([{"Hạng": r["rank"], "Ảnh": r["path"], "Món": r["dish"], **{f"d_{kk}": r["sub"][kk] for kk in FEATS},
                            "D_màu": r["group"]["color"], "D_kết cấu": r["group"]["texture"], "D_hình": r["group"]["shape"],
                            "D tổng": r["distance"], "Similarity": r["similarity"]} for r in res])
        st.dataframe(df.round(3), hide_index=True, use_container_width=True)
        st.caption("d_* : khoảng cách thành phần đã chuẩn hoá bằng Robust Scaling (IQR toàn CSDL, chống nhiễu ngoại lai). "
                   "D tổng = Σ w_nhóm·D_nhóm; Similarity = 1/(1+D).")

with tab2:
    db = DB()
    st.subheader("Thống kê")
    cnt = pd.DataFrame(eng.D["dish"], columns=["Món"]).value_counts().reset_index(name="Số ảnh")
    st.dataframe(cnt, hide_index=True)
    st.subheader("Bảng image / shape_feature / texture_feature (mẫu 20 dòng)")
    for t in ["image", "color_feature", "texture_feature", "shape_feature", "dist_stats"]:
        cur = db.q(f"SELECT * FROM {t} LIMIT 20")
        cols = [d[0] for d in cur.description]
        st.markdown(f"**{t}**")
        st.dataframe(pd.DataFrame(cur.fetchall(), columns=cols), use_container_width=True)
