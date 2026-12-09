import os
import json
import time
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

st.set_page_config(
    page_title="Smart Trash CV - Evaluasi & Demo Model",
    page_icon="♻️",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
METRICS_DIR = os.path.join(REPORTS_DIR, "metrics")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")

CLASS_NAMES = ["Organic", "Recyclable"]
IMG_SIZE = (224, 224)

MODEL_FILES = {
    "Logistic Regression (Tuned)": "logistic_regression_tuned.joblib",
    "Random Forest (Tuned)": "random_forest_tuned.joblib",
    "MobileNetV2 (Optimized)": "mobilenetv2_best.keras",
    "EfficientNetB0 (Optimized)": "efficientnetb0_best.keras",
}


@st.cache_resource(show_spinner="Memuat model Deep Learning...")
def load_dl_models():
    loaded = {}
    missing = []

    dl_candidates = {
        "mobilenetv2": [
            os.path.join(MODELS_DIR, "mobilenetv2_best.keras"),
            os.path.join(MODELS_DIR, "mobilenetv2_optimized_best.keras"),
        ],
        "efficientnetb0": [
            os.path.join(MODELS_DIR, "efficientnetb0_best.keras"),
            os.path.join(MODELS_DIR, "efficientnetb0_optimized_best.keras"),
        ],
    }

    for key, paths in dl_candidates.items():
        found_path = next((p for p in paths if os.path.exists(p)), None)
        if found_path:
            loaded[key] = tf.keras.models.load_model(found_path)
        else:
            loaded[key] = None
            missing.append(os.path.basename(paths[0]))

    return loaded["efficientnetb0"], loaded["mobilenetv2"], missing


@st.cache_data(show_spinner="Memuat metrik evaluasi model...")
def load_evaluation_metrics():
    csv_candidates = [
        os.path.join(METRICS_DIR, "final_model_comparison_metrics.csv"),
        os.path.join(REPORTS_DIR, "final_model_comparison_metrics.csv"),
    ]
    csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)

    if csv_path:
        df = pd.read_csv(csv_path)
        if "File Artefak" not in df.columns:
            def map_artifact(model_label):
                for short_key, fname in MODEL_FILES.items():
                    if short_key.lower() in str(model_label).lower():
                        return fname
                return "-"
            df["File Artefak"] = df["Model"].apply(map_artifact)
        return df, csv_path

    # Fallback jika CSV belum ada: baca dari JSON jika tersedia (tanpa nilai hardcoded bohongan)
    json_files = [
        ("Logistic Regression", "baseline_val_metrics.json", "baseline_logreg.joblib"),
        ("Tuned Logistic Regression", "baseline_tuned_metrics.json", "tuned_baseline_logreg.joblib"),
        ("Random Forest (Initial)", "rf_advanced_initial_metrics.json", "rf_advanced_initial.joblib"),
        ("Random Forest (Tuned)", "rf_advanced_tuned_metrics.json", "rf_advanced_tuned.joblib"),
        ("MobileNetV2 (Optimized)", "dl_mobilenetv2_initial_metrics.json", "mobilenetv2_best.keras"),
        ("EfficientNetB0 (Optimized)", "dl_efficientnetb0_initial_metrics.json", "efficientnetb0_best.keras"),
    ]

    rows = []
    for label, jname, art_name in json_files:
        jpath = os.path.join(REPORTS_DIR, jname)
        if os.path.exists(jpath):
            with open(jpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            rows.append({
                "Model": label,
                "File Artefak": art_name,
                "Accuracy": data.get("accuracy", np.nan),
                "Precision (Weighted)": data.get("precision", data.get("precision_weighted", np.nan)),
                "Recall (Weighted)": data.get("recall", data.get("recall_weighted", np.nan)),
                "F1-Score (Weighted)": data.get("f1_score", data.get("f1_macro", np.nan)),
                "ROC-AUC": data.get("roc_auc", np.nan),
            })

    return pd.DataFrame(rows), None


def preprocess_for_model(pil_image: Image.Image, preprocess_fn) -> np.ndarray:
    resized = pil_image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    return preprocess_fn(arr)


def format_prediction(prob_recyclable: float, threshold: float = 0.5):
    if prob_recyclable >= threshold:
        return "Recyclable", float(prob_recyclable)
    return "Organic", float(1.0 - prob_recyclable)

model_effnet, model_mnet, missing_models = load_dl_models()
df_metrics, metrics_source = load_evaluation_metrics()

st.title("♻️ Smart Trash CV: Perbandingan & Penyajian Model")
st.markdown(
    "Dashboard evaluasi komprehensif dan uji coba klasifikasi sampah (**Organic** vs **Recyclable**) "
    "dari model **Machine Learning Klasik** hingga **Deep Learning**."
)

if missing_models:
    st.warning(
        f"Beberapa file model Deep Learning tidak ditemukan di `{MODELS_DIR}`: "
        f"`{', '.join(missing_models)}`. Tab uji prediksi akan menyesuaikan."
    )

tab1, tab2, tab3 = st.tabs([
    "1. Perbandingan Semua Model",
    "2. Analisis Visual & Confusion Matrix",
    "3. Uji Prediksi Gambar (Best Models)",
])


# ==============================================================================
# 4. TAB 1: PERBANDINGAN METRIK EVALUASI
# ==============================================================================
with tab1:
    st.subheader("Ringkasan Metrik Evaluasi Model (Dinamis dari Laporan)")

    if df_metrics.empty:
        st.error(
            "Data metrik evaluasi belum ditemukan. Jalankan notebook evaluasi terlebih dahulu "
            "hingga menghasilkan `reports/metrics/final_model_comparison_metrics.csv`."
        )
    else:
        if metrics_source:
            st.caption(f"Sumber data metrik: `{os.path.relpath(metrics_source, BASE_DIR)}`")
        else:
            st.caption("Sumber data metrik: File JSON di folder `reports/`")

        # Kartu ringkasan metrik terbaik
        k1, k2, k3 = st.columns(3)

        if "Accuracy" in df_metrics.columns and df_metrics["Accuracy"].notna().any():
            best_acc_row = df_metrics.loc[df_metrics["Accuracy"].idxmax()]
            k1.metric(
                "Akurasi Tertinggi",
                f"{best_acc_row['Accuracy'] * 100:.2f}%",
                best_acc_row["Model"],
            )
        else:
            k1.metric("Akurasi Tertinggi", "N/A")

        f1_col = "F1-Score (Weighted)" if "F1-Score (Weighted)" in df_metrics.columns else (
            "F1-Macro" if "F1-Macro" in df_metrics.columns else None
        )
        if f1_col and df_metrics[f1_col].notna().any():
            best_f1_row = df_metrics.loc[df_metrics[f1_col].idxmax()]
            k2.metric(
                f"Skor {f1_col} Terbaik",
                f"{best_f1_row[f1_col]:.4f}",
                best_f1_row["Model"],
            )
        else:
            k2.metric("F1-Score Terbaik", "N/A")

        if "Latency (ms/img)" in df_metrics.columns and df_metrics["Latency (ms/img)"].notna().any():
            fastest_row = df_metrics.loc[df_metrics["Latency (ms/img)"].idxmin()]
            k3.metric(
                "Latensi Tercepat",
                f"{fastest_row['Latency (ms/img)']:.2f} ms/img",
                fastest_row["Model"],
            )
        else:
            k3.metric("Latensi Tercepat", "N/A")

        # Format kolom numerik untuk tampilan tabel
        display_df = df_metrics.copy()
        percent_cols = ["Accuracy", "Precision (Weighted)", "Recall (Weighted)", "F1-Score (Weighted)", "F1-Macro"]
        for col in percent_cols:
            if col in display_df.columns:
                display_df[col] = display_df[col].apply(lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "-")

        if "ROC-AUC" in display_df.columns:
            display_df["ROC-AUC"] = display_df["ROC-AUC"].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "-")

        for tcol in ["Train Time (s)", "Inference Time (s)"]:
            if tcol in display_df.columns:
                display_df[tcol] = display_df[tcol].apply(lambda v: f"{v:.2f} s" if pd.notna(v) else "-")

        if "Latency (ms/img)" in display_df.columns:
            display_df["Latency (ms/img)"] = display_df["Latency (ms/img)"].apply(
                lambda v: f"{v:.2f} ms" if pd.notna(v) else "-"
            )

        st.dataframe(display_df, width="stretch", hide_index=True)


# ==============================================================================
# 5. TAB 2: GALERI VISUALISASI EVALUASI
# ==============================================================================
with tab2:
    st.subheader("Visualisasi Hasil Evaluasi dari Folder `reports/figures`")

    gallery_items = [
        ("Perbandingan Confusion Matrix (4 Model)", "confusion_matrices_4_models.png"),
        ("Trade-off Performa & Latensi Inferensi", "model_performance_and_latency_comparison.png"),
        ("Error Analysis Model Terbaik", "error_analysis_best_model.png"),
        ("Confusion Matrix: Random Forest (Tuned vs Initial)", "05_rf_tuned_vs_initial_cm.png"),
        ("Confusion Matrix: Deep Learning Models", "09_dl_val_confusion_matrices.png"),
        ("ROC Curves: Deep Learning Validation", "10_dl_val_roc_curves.png"),
        ("Sampel Prediksi Deep Learning", "11_dl_sample_predictions.png"),
    ]

    available_items = [
        (title, os.path.join(FIGURES_DIR, fname))
        for title, fname in gallery_items
        if os.path.exists(os.path.join(FIGURES_DIR, fname))
    ]

    if not available_items:
        st.info(
            f"Belum ada gambar evaluasi di `{FIGURES_DIR}`. "
            "Jalankan cell visualisasi pada notebook evaluasi untuk menghasilkan grafik."
        )
    else:
        col_left, col_right = st.columns(2)
        for idx, (title, img_path) in enumerate(available_items):
            target_col = col_left if idx % 2 == 0 else col_right
            with target_col:
                st.markdown(f"**{title}**")
                st.image(img_path, width="stretch")


# ==============================================================================
# 6. TAB 3: DEMO PREDIKSI REAL-TIME
# ==============================================================================
with tab3:
    st.subheader("Uji Coba Klasifikasi Sampah Secara Langsung")

    threshold = st.slider(
        "Threshold Probabilitas Kelas Recyclable",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Nilai probabilitas minimal agar gambar diklasifikasikan sebagai Recyclable.",
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar sampah (JPG / PNG / WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is not None:
        pil_image = Image.open(uploaded_file).convert("RGB")
        col_img, col_pred = st.columns([1, 2])

        with col_img:
            st.image(pil_image, caption="Gambar yang Diunggah", width="stretch")

        with col_pred:
            c1, c2 = st.columns(2)

            with c1:
                st.markdown("### EfficientNetB0")
                if model_effnet is not None:
                    inp_eff = preprocess_for_model(pil_image, efficientnet_preprocess)
                    t0 = time.perf_counter()
                    prob_eff = float(model_effnet.predict(inp_eff, verbose=0)[0][0])
                    lat_eff_ms = (time.perf_counter() - t0) * 1000.0

                    label_eff, conf_eff = format_prediction(prob_eff, threshold=threshold)
                    st.metric("Hasil Klasifikasi", label_eff)
                    st.progress(min(max(conf_eff, 0.0), 1.0), text=f"Confidence: {conf_eff:.2%}")
                    st.caption(
                        f"Prob. Recyclable: `{prob_eff:.4f}` | Waktu inferensi: `{lat_eff_ms:.1f} ms`"
                    )
                else:
                    st.info("Model EfficientNetB0 belum tersedia.")

            with c2:
                st.markdown("### MobileNetV2")
                if model_mnet is not None:
                    inp_mnet = preprocess_for_model(pil_image, mobilenet_preprocess)
                    t0 = time.perf_counter()
                    prob_mnet = float(model_mnet.predict(inp_mnet, verbose=0)[0][0])
                    lat_mnet_ms = (time.perf_counter() - t0) * 1000.0

                    label_mnet, conf_mnet = format_prediction(prob_mnet, threshold=threshold)
                    st.metric("Hasil Klasifikasi", label_mnet)
                    st.progress(min(max(conf_mnet, 0.0), 1.0), text=f"Confidence: {conf_mnet:.2%}")
                    st.caption(
                        f"Prob. Recyclable: `{prob_mnet:.4f}` | Waktu inferensi: `{lat_mnet_ms:.1f} ms`"
                    )
                else:
                    st.info("Model MobileNetV2 belum tersedia.")