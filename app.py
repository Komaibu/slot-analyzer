import streamlit as st
import cv2
import numpy as np
import pandas as pd
import glob
import os
import re
import zipfile
import easyocr
import tempfile
from scipy import stats

# ==========================================
# 設定パラメータ
# ==========================================
CONFIDENCE_THRESHOLD = 0.40
COLOR_THRESHOLDS = {
    "red": {
        "range1": (np.array([0, 100, 100]), np.array([10, 255, 255])),
        "range2": (np.array([170, 100, 100]), np.array([179, 255, 255])),
    },
    "orange": {
        "range1": (np.array([11, 100, 100]), np.array([25, 255, 255])),
        "range2": None,
    },
}
COLOR_AREA_THRESHOLD = 0.30
COLOR_BOX_SIZE = 40
ROW_GROUPING_TOLERANCE = 25
BLOCK_SPLIT_MODE = "half_ud"
BLOCK_GAP_THRESHOLD = 80
BLOCK_MACHINES_PER_GROUP = 6

# ==========================================
# EasyOCRの読み込み（キャッシュ化して高速化）
# ==========================================
@st.cache_resource
def load_reader():
    # PCにGPU(NVIDIA)がある場合は gpu=True にすると爆速になります
    return easyocr.Reader(['en'], gpu=False)

# ==========================================
# 関数定義
# ==========================================
def get_color_from_roi(image, cx, cy, box_size=COLOR_BOX_SIZE):
    h_img, w_img = image.shape[:2]
    half = box_size // 2
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(w_img, cx + half), min(h_img, cy + half)

    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return "none"

    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total_pixels = roi.shape[0] * roi.shape[1]

    red_cfg = COLOR_THRESHOLDS["red"]
    mask_red = cv2.inRange(hsv_roi, red_cfg["range1"][0], red_cfg["range1"][1])
    if red_cfg["range2"] is not None:
        mask_red2 = cv2.inRange(hsv_roi, red_cfg["range2"][0], red_cfg["range2"][1])
        mask_red = cv2.bitwise_or(mask_red, mask_red2)
    red_ratio = cv2.countNonZero(mask_red) / total_pixels

    orange_cfg = COLOR_THRESHOLDS["orange"]
    mask_orange = cv2.inRange(hsv_roi, orange_cfg["range1"][0], orange_cfg["range1"][1])
    orange_ratio = cv2.countNonZero(mask_orange) / total_pixels

    if red_ratio >= COLOR_AREA_THRESHOLD and red_ratio >= orange_ratio:
        return "red"
    elif orange_ratio >= COLOR_AREA_THRESHOLD:
        return "orange"
    else:
        return "none"

def infer_layout_from_positions(df_raw):
    pos_median = df_raw.groupby("machine_no")[["x", "y"]].median().reset_index()
    img_height_median = df_raw["image_height"].median()
    pos_sorted_by_y = pos_median.sort_values("y").reset_index(drop=True)
    
    row_groups = []
    row_y_centers = []

    for idx, row in pos_sorted_by_y.iterrows():
        y_val = row["y"]
        placed = False
        for i, y_center in enumerate(row_y_centers):
            if abs(y_val - y_center) <= ROW_GROUPING_TOLERANCE:
                row_groups[i].append(idx)
                row_y_centers[i] = pos_sorted_by_y.loc[row_groups[i], "y"].mean()
                placed = True
                break
        if not placed:
            row_groups.append([idx])
            row_y_centers.append(y_val)

    row_order = np.argsort(row_y_centers)
    layout_lookup = {}

    for row_label_idx, group_idx in enumerate(row_order, start=1):
        row_label = f"行{row_label_idx}"
        indices = row_groups[group_idx]
        row_df = pos_sorted_by_y.loc[indices].sort_values("x").reset_index(drop=True)

        block_labels = []
        if BLOCK_SPLIT_MODE == "half_ud":
            for i in range(len(row_df)):
                y_val = row_df.loc[i, "y"]
                block_labels.append("上半分" if y_val < img_height_median / 2 else "下半分")
        
        n = len(row_df)
        for i in range(n):
            machine_no = row_df.loc[i, "machine_no"]
            layout_lookup[machine_no] = {
                "row": row_label,
                "block": block_labels[i] if block_labels else f"ブロック{i//BLOCK_MACHINES_PER_GROUP+1}",
                "corner": (i == 0 or i == n - 1),
                "corner2": (n >= 4) and (i == 1 or i == n - 2),
            }
    return layout_lookup

# ==========================================
# Web UI 部分 (Streamlit)
# ==========================================
st.set_page_config(page_title="島図法則分析", layout="wide")
st.title("🎰 パチスロ島図 法則性分析ツール")
st.markdown("7のつく日などの島図画像が入ったZIPファイルをアップロードして、法則を自動分析します。")

# モデルのロード
reader = load_reader()

uploaded_zip = st.file_uploader("島図のZIPファイルをアップロード", type=["zip"])

if uploaded_zip is not None:
    if st.button("分析を開始する"):
        # 一時フォルダを作成して処理
        with tempfile.TemporaryDirectory() as temp_dir:
            zip_path = os.path.join(temp_dir, "uploaded.zip")
            with open(zip_path, "wb") as f:
                f.write(uploaded_zip.getbuffer())
            
            extract_dir = os.path.join(temp_dir, "extracted")
            os.makedirs(extract_dir, exist_ok=True)
            
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(extract_dir)

            image_files = []
            for ext in ["*.png", "*.PNG", "*.jpg", "*.JPG", "*.jpeg", "*.JPEG"]:
                image_files.extend(glob.glob(os.path.join(extract_dir, "**", ext), recursive=True))
            image_files = [f for f in image_files if not os.path.basename(f).startswith(".")]

            if not image_files:
                st.error("ZIP内に画像が見つかりませんでした。")
            else:
                st.success(f"{len(image_files)} 枚の画像を検出しました。OCR処理を開始します...")
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                raw_records = []

                for idx, img_path in enumerate(image_files, start=1):
                    status_text.text(f"処理中: {idx} / {len(image_files)} 枚目")
                    
                    img_array = np.fromfile(img_path, np.uint8)
                    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                    
                    if image is not None:
                        results = reader.readtext(image, allowlist="0123456789")
                        for bbox, text, conf in results:
                            if conf >= CONFIDENCE_THRESHOLD:
                                text_clean = text.strip()
                                if re.fullmatch(r"\d{4}", text_clean):
                                    xs = [pt[0] for pt in bbox]
                                    ys = [pt[1] for pt in bbox]
                                    cx, cy = int(np.mean(xs)), int(np.mean(ys))
                                    color = get_color_from_roi(image, cx, cy)
                                    
                                    raw_records.append({
                                        "day_id": f"Day_{idx:02d}",
                                        "image_name": os.path.basename(img_path),
                                        "machine_no": text_clean,
                                        "x": cx, "y": cy,
                                        "image_height": image.shape[0],
                                        "color": color
                                    })
                    progress_bar.progress(idx / len(image_files))

                status_text.text("OCR完了。法則を計算中...")
                df_raw = pd.DataFrame(raw_records)

                if df_raw.empty:
                    st.error("台番号を検出できませんでした。")
                else:
                    layout_lookup = infer_layout_from_positions(df_raw)
                    
                    final_records = []
                    for _, r in df_raw.iterrows():
                        ly = layout_lookup.get(r["machine_no"])
                        if ly:
                            final_records.append({
                                "day_id": r["day_id"],
                                "machine_no": r["machine_no"],
                                "row": ly["row"],
                                "block": ly["block"],
                                "corner": ly["corner"],
                                "corner2": ly["corner2"],
                                "color": r["color"]
                            })
                    df_final = pd.DataFrame(final_records)
                    
                    total_days = df_final["day_id"].nunique()
                    
                    # 分析結果の表示エリア
                    st.header("📊 分析結果")
                    st.write(f"分析サンプル数: **{total_days} 回分**")

                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("🏆 ヒット率 TOP 10")
                        hit_counts = df_final[df_final["color"].isin(["red", "orange"])].groupby("machine_no").size()
                        hit_rate = (hit_counts / total_days * 100)
                        top10 = pd.DataFrame({"ヒット回数": hit_counts, "勝率(%)": hit_rate}).sort_values("勝率(%)", ascending=False).head(10)
                        st.dataframe(top10.style.format({"勝率(%)": "{:.1f}%"}))

                    with col2:
                        st.subheader("🧩 ブロック塊の法則")
                        block_hits = df_final[df_final["color"].isin(["red", "orange"])].groupby("block").size()
                        block_rate = (block_hits / total_days).rename("平均ヒット数/回").sort_values(ascending=False)
                        st.dataframe(block_rate)
                        
                        corner_hits = df_final[(df_final["corner"] == True) & (df_final["color"].isin(["red", "orange"]))].shape[0]
                        total_hits = max(1, df_final[df_final["color"].isin(["red", "orange"])].shape[0])
                        st.write(f"- **角台への投入比率:** {(corner_hits/total_hits*100):.1f}%")

                    # CSVダウンロードボタン
                    st.markdown("---")
                    csv = df_final.to_csv(index=False).encode('utf-8-sig')
                    st.download_button(
                        label="📥 生データをCSVでダウンロード",
                        data=csv,
                        file_name="anaslo_analysis.csv",
                        mime="text/csv",
                    )