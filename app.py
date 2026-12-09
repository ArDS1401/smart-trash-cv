import os
import re
import time
import json
from pathlib import Path

import numpy as np
import cv2
import joblib
import streamlit as st
import tensorflow as tf
from PIL import Image
from skimage.feature import hog
from huggingface_hub import snapshot_download


st.set_page_config(
    page_title="Smart Trash CV - Prediksi Gambar",
    page_icon="♻️",
    layout="wide",
)

# ==============================================================================
# KONFIGURASI REPO HUGGING FACE & DIREKTORI LOKAL
# ==============================================================================
HF_REPO_ID = "mrards14/smart-cv-trash"

BASE_DIR = Path(__file__).resolve().parent
LOCAL_MODELS_DIR = BASE_DIR / "models"
FINAL_METRICS_PATH = BASE_DIR / "reports" / "metrics" / "final_test_metrics.json"
VALIDATION_METRIC_PATHS = (
    BASE_DIR / "reports" / "metrics" / "baseline_tuned_metrics.json",
    BASE_DIR / "reports" / "metrics" / "rf_tuned_val_metrics.json",
    BASE_DIR / "reports" / "metrics" / "dl_final_val_metrics.json",
)
CLASS_NAMES = ("Non-Recyclable", "Recyclable")
CLASSICAL_FEATURE_COUNT = 6180
BASELINE_FEATURE_COUNT = 96


# ==============================================================================
# SINKRONISASI MODEL DARI HUGGING FACE HUB
# ==============================================================================
@st.cache_resource(show_spinner=f"Mengunduh artefak model dari Hugging Face ({HF_REPO_ID})...")
def sync_hf_models(repo_id: str) -> Path:
    # Mengambil token otomatis jika diatur di st.secrets atau env variable (opsional untuk repo publik)
    hf_token = None
    try:
        hf_token = st.secrets.get("HF_TOKEN")
    except Exception:
        hf_token = os.environ.get("HF_TOKEN")

    try:
        downloaded_dir = snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            allow_patterns=["*.keras", "*.joblib", "*.json"],
            token=hf_token,
        )
        return Path(downloaded_dir)
    except Exception as exc:
        if LOCAL_MODELS_DIR.exists():
            st.warning(
                f"Gagal terhubung ke Hugging Face ({exc}). Menggunakan folder lokal `{LOCAL_MODELS_DIR}`."
            )
            return LOCAL_MODELS_DIR
        raise RuntimeError(
            f"Gagal mengunduh model dari Hugging Face `{repo_id}` dan folder lokal `{LOCAL_MODELS_DIR}` tidak ditemukan: {exc}"
        ) from exc


def discover_model_artifacts(models_root: Path):
    if not models_root.exists():
        return []
    return sorted(
        (
            path
            for path in models_root.rglob("*")
            if path.is_file()
            and path.name.lower() != "standard_scaler.joblib"
            and path.suffix.lower() in {".keras", ".joblib"}
        ),
        key=lambda path: path.name.lower(),
    )


def discover_scaler(models_root: Path):
    # Cari di cache Hugging Face terlebih dahulu, lalu fallback ke folder lokal
    hf_scaler = next(models_root.rglob("standard_scaler.joblib"), None)
    if hf_scaler and hf_scaler.is_file():
        return hf_scaler

    candidates = (
        LOCAL_MODELS_DIR / "standard_scaler.joblib",
        BASE_DIR / "processed" / "standard_scaler.joblib",
    )
    return next((path for path in candidates if path.is_file()), None)


def resolve_metrics_file(default_local_path: Path, models_root: Path) -> Path | None:
    if default_local_path.is_file():
        return default_local_path
    hf_match = next(models_root.rglob(default_local_path.name), None)
    if hf_match and hf_match.is_file():
        return hf_match
    return None


def display_model_name(path: Path):
    name = path.stem.replace("_optimized_best", "").replace("_best", "")
    name = re.sub(r"[_-]+", " ", name).title()
    return (
        name.replace("Mobilenetv2", "MobileNetV2")
        .replace("Efficientnetb0", "EfficientNetB0")
        .replace("Logreg", "LogReg")
    )


def model_family(name: str):
    normalized = re.sub(r"[^a-z0-9]", "", name.lower())
    if "efficientnetb0" in normalized:
        return "efficientnetb0"
    if "mobilenetv2" in normalized:
        return "mobilenetv2"
    if "randomforest" in normalized or "rfadvanced" in normalized:
        return "randomforest"
    if "logisticregression" in normalized or "logreg" in normalized:
        return "logisticregression"
    return None


def select_best_artifact(artifacts, models_root: Path):
    final_metrics_file = resolve_metrics_file(FINAL_METRICS_PATH, models_root)
    if final_metrics_file is None:
        raise FileNotFoundError(
            f"Laporan evaluasi final tidak ditemukan di lokal ({FINAL_METRICS_PATH}) "
            f"maupun di repo Hugging Face ({HF_REPO_ID})."
        )

    with final_metrics_file.open(encoding="utf-8") as metrics_file:
        final_report = json.load(metrics_file)

    model_scores = []
    for default_path in VALIDATION_METRIC_PATHS:
        metrics_path = resolve_metrics_file(default_path, models_root)
        if metrics_path is None:
            continue

        with metrics_path.open(encoding="utf-8") as metrics_file:
            validation_report = json.load(metrics_file)

        if metrics_path.name == "baseline_tuned_metrics.json":
            model_name = validation_report.get("model_name", "Logistic Regression Tuned")
            score = validation_report.get("val_f1_macro")
            if score is not None:
                model_scores.append((float(score), model_name, model_family(model_name)))
        elif metrics_path.name == "rf_tuned_val_metrics.json":
            model_name = validation_report.get("model", "Random Forest Tuned")
            score = validation_report.get("val_metrics", {}).get("f1_macro")
            if score is not None:
                model_scores.append((float(score), model_name, model_family(model_name)))
        else:
            for model_name, details in validation_report.get("models", {}).items():
                score = details.get("metrics", {}).get("val_f1_macro")
                if score is not None:
                    model_scores.append(
                        (float(score), model_name, model_family(model_name))
                    )

    model_scores = [result for result in model_scores if result[2] is not None]
    model_scores.sort(reverse=True)

    for score, model_name, family in model_scores:
        matching_artifacts = [
            artifact
            for artifact in artifacts
            if model_family(artifact.stem) == family
        ]
        if not matching_artifacts:
            continue

        wants_tuned = "tuned" in model_name.lower()
        matching_artifacts.sort(
            key=lambda artifact: (
                ("tuned" in artifact.stem.lower()) != wants_tuned,
                artifact.name.lower(),
            )
        )
        return (
            matching_artifacts[0],
            model_name,
            score,
            float(final_report.get("meta", {}).get("threshold", 0.5)),
        )

    raise FileNotFoundError(
        "Tidak ada artefak model yang cocok dengan model pada laporan evaluasi final."
    )


@st.cache_resource(show_spinner="Memuat model Deep Learning...")
def load_keras_model(model_path: str):
    return tf.keras.models.load_model(model_path, compile=False)


@st.cache_resource(show_spinner="Memuat model Machine Learning...")
def load_classical_model(model_path: str):
    return joblib.load(model_path)


@st.cache_resource(show_spinner="Memuat scaler...")
def load_feature_scaler(scaler_path: str):
    return joblib.load(scaler_path)


def discover_prediction_artifacts(model_paths, scaler_path):
    prediction_paths = []
    unsupported_paths = []
    scaler_feature_count = None
    if scaler_path is not None:
        scaler = load_feature_scaler(str(scaler_path))
        scaler_feature_count = getattr(scaler, "n_features_in_", None)

    for path in model_paths:
        if path.suffix.lower() == ".keras":
            prediction_paths.append(path)
            continue

        model = load_classical_model(str(path))
        feature_count = getattr(model, "n_features_in_", None)
        if feature_count == CLASSICAL_FEATURE_COUNT or (
            feature_count == BASELINE_FEATURE_COUNT
            and scaler_feature_count == CLASSICAL_FEATURE_COUNT
        ):
            prediction_paths.append(path)
        else:
            unsupported_paths.append(path)
    return prediction_paths, unsupported_paths


def extract_classical_features(image, image_size):
    width, height = image_size
    rgb_image = np.asarray(image.convert("RGB"), dtype=np.uint8)
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    resized = cv2.resize(bgr_image, (int(width), int(height)))

    color_histograms = []
    for channel in range(3):
        histogram = cv2.calcHist([resized], [channel], None, [32], [0, 256])
        cv2.normalize(histogram, histogram)
        color_histograms.extend(histogram.flatten())

    grayscale = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hog_features = hog(
        grayscale,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return np.hstack([color_histograms, hog_features]).astype(np.float32).reshape(1, -1)


def classical_probability(model, features, scaler_path):
    feature_count = int(model.n_features_in_)
    if feature_count == BASELINE_FEATURE_COUNT:
        if scaler_path is None:
            raise FileNotFoundError(
                "Baseline Logistic Regression membutuhkan standard_scaler.joblib."
            )
        scaler = load_feature_scaler(str(scaler_path))
        if getattr(scaler, "n_features_in_", None) != features.shape[1]:
            raise ValueError(
                f"Scaler harus menerima {features.shape[1]} fitur, tetapi scaler "
                f"yang tersedia menerima {getattr(scaler, 'n_features_in_', 'jumlah tidak diketahui')}."
            )
        features = scaler.transform(features)[:, :BASELINE_FEATURE_COUNT]
    elif feature_count != features.shape[1]:
        raise ValueError(
            f"Jumlah fitur hasil ekstraksi ({features.shape[1]}) tidak cocok "
            f"dengan kebutuhan model ({feature_count})."
        )

    probabilities = model.predict_proba(features)[0]
    classes = np.asarray(model.classes_)
    positive_class = np.flatnonzero(classes == 1)
    if positive_class.size != 1:
        raise ValueError("Model tidak memiliki tepat satu kelas positif berlabel 1.")
    return float(probabilities[positive_class[0]])


def prepare_image(image, model, fallback_size):
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    height, width = input_shape[1:3]
    if height is None or width is None:
        height, width = fallback_size

    resized = image.convert("RGB").resize(
        (int(width), int(height)),
        Image.Resampling.BILINEAR,
    )
    # These exported models include their own architecture-specific rescaling.
    image_array = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(image_array, axis=0)


def positive_probability(model, image_array):
    prediction = np.asarray(model.predict(image_array, verbose=0))
    if prediction.size != 1:
        raise ValueError(
            f"Model mengeluarkan {prediction.size} nilai; aplikasi mengharapkan "
            "satu probabilitas sigmoid untuk kelas Recyclable."
        )
    return float(prediction.reshape(-1)[0])


# ==============================================================================
# EKSEKUSI UTAMA APLIKASI
# ==============================================================================
try:
    models_root = sync_hf_models(HF_REPO_ID)
except RuntimeError as err:
    st.error(str(err))
    st.stop()

model_artifacts = discover_model_artifacts(models_root)
scaler_path = discover_scaler(models_root)
prediction_artifacts, _ = discover_prediction_artifacts(
    model_artifacts,
    scaler_path,
)

st.title("♻️ Prediksi Jenis Sampah")
st.markdown(
    f"Unggah gambar sampah untuk mengklasifikasikannya menggunakan model terbaik "
    f"dari repositori Hugging Face [`{HF_REPO_ID}`](https://huggingface.co/{HF_REPO_ID})."
)

st.subheader("Klasifikasi gambar")
if not prediction_artifacts:
    st.warning(
        f"Tidak ada model dengan preprocessing yang diperlukan untuk prediksi di `{HF_REPO_ID}`."
    )
else:
    try:
        (
            selected_artifact,
            best_model_name,
            best_f1_macro,
            threshold,
        ) = select_best_artifact(prediction_artifacts, models_root)
    except (FileNotFoundError, json.JSONDecodeError) as error:
        st.error(f"Tidak dapat menentukan model terbaik: {error}")
        st.stop()

    st.caption(
        f"Model terbaik: **{display_model_name(selected_artifact)}** "
        f"(F1-Macro {best_f1_macro:.4f}; {best_model_name}). "
        f"Threshold keputusan: {threshold:.2f}."
    )
    uploaded_file = st.file_uploader(
        "Unggah gambar sampah",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is not None:
        with Image.open(uploaded_file) as opened_image:
            image = opened_image.convert("RGB")

        col_image, col_results = st.columns([1, 2])
        with col_image:
            st.image(image, caption="Gambar yang diunggah", use_container_width=True)

        with col_results:
            started_at = time.perf_counter()
            if selected_artifact.suffix.lower() == ".keras":
                model = load_keras_model(str(selected_artifact))
                model_input = prepare_image(image, model, (224, 224))
                probability = positive_probability(model, model_input)
            else:
                model = load_classical_model(str(selected_artifact))
                features = extract_classical_features(image, (224, 224))
                probability = classical_probability(model, features, scaler_path)
            elapsed_ms = (time.perf_counter() - started_at) * 1000
            label_index = int(probability >= threshold)
            confidence = probability if label_index == 1 else 1.0 - probability

            st.markdown(f"### {display_model_name(selected_artifact)}")
            st.metric("Hasil klasifikasi", CLASS_NAMES[label_index])
            st.progress(
                min(max(confidence, 0.0), 1.0),
                text=f"Confidence: {confidence:.2%}",
            )
            st.caption(
                f"Prob. Recyclable: `{probability:.4f}` · "
                f"Waktu inferensi: `{elapsed_ms:.1f} ms`"
            )