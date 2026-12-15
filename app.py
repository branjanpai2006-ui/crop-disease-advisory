"""AI-Based Crop Disease Detection and Intelligent Agricultural Advisory Framework."""
from __future__ import annotations

import gc
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from threading import Lock
from urllib.parse import quote_plus

import numpy as np
from flask import Flask, flash, jsonify, redirect, render_template, request, send_from_directory, session, url_for
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "history.sqlite3"
MODEL_PATH = Path(os.environ.get("ARABIAN_JASMINE_MODEL_PATH", ROOT / "models" / "arabian_jasmine_model.keras"))
LEAF_DETECTOR_PATH = Path(os.environ.get("LEAF_DETECTOR_MODEL_PATH", ROOT / "models" / "leaf_detector.keras"))
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
IMAGE_SIZE = (160, 160)
LEAF_CLASS_INDEX = 0
LEAF_GATE_CLASS_COUNT = 2
LEAF_GATE_THRESHOLD = 0.8
CLASSES = [
    "Anthracnose", "Chlorosis", "Dried Leaf", "Healthy",
    "Initial Stage", "Leaf Blight", "Leaf Spot", "Pest Damage",
]

ADVICE = {
    "Healthy": ("No concerning leaf condition was identified. Continue routine checks and follow local jasmine care guidance.", "ಎಲೆಯ ಸ್ಥಿತಿಯಲ್ಲಿ ಗಮನಾರ್ಹ ಸಮಸ್ಯೆ ಕಂಡುಬಂದಿಲ್ಲ. ನಿಯಮಿತವಾಗಿ ಪರಿಶೀಲಿಸಿ, ಸ್ಥಳೀಯ ಮಲ್ಲಿಗೆ ಆರೈಕೆ ಸಲಹೆಗಳನ್ನು ಅನುಸರಿಸಿ."),
    "Anthracnose": ("Remove fallen and badly affected leaves, keep foliage as dry as practical, and improve airflow. Ask a local horticulture expert to confirm the cause before treatment.", "ಉದುರಿದ ಮತ್ತು ಹೆಚ್ಚು ಬಾಧಿತ ಎಲೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ, ಎಲೆಗಳು ಸಾಧ್ಯವಾದಷ್ಟು ಒಣವಾಗಿರುವಂತೆ ನೋಡಿಕೊಳ್ಳಿ ಮತ್ತು ಗಾಳಿಯ ಸಂಚಾರ ಹೆಚ್ಚಿಸಿ. ಚಿಕಿತ್ಸೆಗೂ ಮೊದಲು ಸ್ಥಳೀಯ ತೋಟಗಾರಿಕೆ ತಜ್ಞರಿಂದ ಕಾರಣವನ್ನು ದೃಢಪಡಿಸಿ."),
    "Chlorosis": ("Check whether yellowing affects new or older leaves, review watering and nutrition, and seek local advice before applying fertilizer or other products.", "ಹಳದಿಯಾಗುವಿಕೆ ಹೊಸ ಅಥವಾ ಹಳೆಯ ಎಲೆಗಳಲ್ಲಿ ಇದೆಯೇ ಗಮನಿಸಿ, ನೀರಾವರಿ ಮತ್ತು ಪೋಷಕಾಂಶಗಳನ್ನು ಪರಿಶೀಲಿಸಿ. ಗೊಬ್ಬರ ಅಥವಾ ಇತರ ಉತ್ಪನ್ನ ಬಳಸುವ ಮೊದಲು ಸ್ಥಳೀಯ ಸಲಹೆ ಪಡೆಯಿರಿ."),
    "Dried Leaf": ("Check soil moisture and recent heat or watering changes. Remove fully dry leaves with clean tools and monitor new growth.", "ಮಣ್ಣಿನ ತೇವಾಂಶ, ಇತ್ತೀಚಿನ ಬಿಸಿಲು ಮತ್ತು ನೀರಾವರಿ ಬದಲಾವಣೆಗಳನ್ನು ಪರಿಶೀಲಿಸಿ. ಸಂಪೂರ್ಣ ಒಣಗಿದ ಎಲೆಗಳನ್ನು ಸ್ವಚ್ಛ ಉಪಕರಣದಿಂದ ತೆಗೆದು ಹೊಸ ಬೆಳವಣಿಗೆಯನ್ನು ಗಮನಿಸಿ."),
    "Initial Stage": ("This dataset label means early or unclear symptoms, not a confirmed disease. Take a clear follow-up photo and ask a local horticulture expert if symptoms progress.", "ಈ ಡೇಟಾಸೆಟ್ ವರ್ಗವು ಆರಂಭಿಕ ಅಥವಾ ಸ್ಪಷ್ಟವಲ್ಲದ ಲಕ್ಷಣಗಳನ್ನು ಸೂಚಿಸುತ್ತದೆ; ದೃಢಪಟ್ಟ ರೋಗವಲ್ಲ. ಮತ್ತೆ ಸ್ಪಷ್ಟ ಚಿತ್ರ ತೆಗೆದು, ಲಕ್ಷಣಗಳು ಹೆಚ್ಚಾದರೆ ಸ್ಥಳೀಯ ತೋಟಗಾರಿಕೆ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ."),
    "Leaf Blight": ("Remove badly affected leaves, avoid prolonged leaf wetness, and monitor nearby jasmine plants. Confirm the diagnosis locally before treatment.", "ಹೆಚ್ಚು ಬಾಧಿತ ಎಲೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ, ಎಲೆಗಳು ದೀರ್ಘಕಾಲ ತೇವವಾಗಿರುವುದನ್ನು ತಪ್ಪಿಸಿ ಮತ್ತು ಹತ್ತಿರದ ಮಲ್ಲಿಗೆ ಸಸ್ಯಗಳನ್ನು ಗಮನಿಸಿ. ಚಿಕಿತ್ಸೆಗೂ ಮೊದಲು ಸ್ಥಳೀಯವಾಗಿ ರೋಗವನ್ನು ದೃಢಪಡಿಸಿ."),
    "Leaf Spot": ("Avoid splashing water between plants, remove fallen affected leaves, and monitor whether spots spread. Seek local confirmation before treatment.", "ಸಸ್ಯಗಳ ನಡುವೆ ನೀರು ಚಿಮ್ಮುವುದನ್ನು ತಪ್ಪಿಸಿ, ಬಾಧಿತ ಉದುರಿದ ಎಲೆಗಳನ್ನು ತೆಗೆದು ಕಲೆಗಳು ಹರಡುತ್ತಿವೆಯೇ ಗಮನಿಸಿ. ಚಿಕಿತ್ಸೆಗೂ ಮೊದಲು ಸ್ಥಳೀಯ ದೃಢೀಕರಣ ಪಡೆಯಿರಿ."),
    "Pest Damage": ("Inspect both sides of leaves and nearby stems for insects or feeding signs. Identify the pest with local expert help before choosing any control.", "ಎಲೆಗಳ ಎರಡೂ ಬದಿಗಳು ಮತ್ತು ಹತ್ತಿರದ ಕಾಂಡಗಳಲ್ಲಿ ಕೀಟ ಅಥವಾ ತಿನ್ನುವ ಗುರುತುಗಳಿವೆಯೇ ಪರಿಶೀಲಿಸಿ. ನಿಯಂತ್ರಣ ಕ್ರಮ ಆರಿಸುವ ಮೊದಲು ಸ್ಥಳೀಯ ತಜ್ಞರಿಂದ ಕೀಟವನ್ನು ಗುರುತಿಸಿ."),
}
SYMPTOMS = {
    "Anthracnose": ("Dark, sunken or irregular spots may appear on leaves.", "ಎಲೆಗಳ ಮೇಲೆ ಕಪ್ಪು, ಕುಸಿದ ಅಥವಾ ಅಸಮ ಆಕಾರದ ಕಲೆಗಳು ಕಾಣಿಸಬಹುದು."),
    "Chlorosis": ("Leaf tissue may appear yellow while veins remain greener.", "ನಾಳಗಳು ಹಸಿರಾಗಿರುವಾಗ ಎಲೆಯ ಭಾಗ ಹಳದಿಯಾಗಿ ಕಾಣಿಸಬಹುದು."),
    "Dried Leaf": ("Parts of a leaf may look dry, brown, curled or brittle.", "ಎಲೆಯ ಭಾಗಗಳು ಒಣಗಿ, ಕಂದು ಬಣ್ಣವಾಗಿ, ಮುದುಡಿ ಅಥವಾ ಸುಲಭವಾಗಿ ಮುರಿಯುವಂತೆ ಕಾಣಬಹುದು."),
    "Healthy": ("No clear visible leaf symptoms were identified by the model.", "ಮಾದರಿಯು ಸ್ಪಷ್ಟವಾಗಿ ಕಾಣುವ ಎಲೆ ಲಕ್ಷಣಗಳನ್ನು ಗುರುತಿಸಿಲ್ಲ."),
    "Initial Stage": ("Early or unclear changes may be present; this class does not identify a specific disease.", "ಆರಂಭಿಕ ಅಥವಾ ಸ್ಪಷ್ಟವಲ್ಲದ ಬದಲಾವಣೆಗಳಿರಬಹುದು; ಈ ವರ್ಗವು ನಿರ್ದಿಷ್ಟ ರೋಗವನ್ನು ಗುರುತಿಸುವುದಿಲ್ಲ."),
    "Leaf Blight": ("Larger brown or dark patches may affect parts of the leaf.", "ಎಲೆಯ ಭಾಗಗಳಲ್ಲಿ ದೊಡ್ಡ ಕಂದು ಅಥವಾ ಕಪ್ಪು ಚುಕ್ಕೆಗಳು ಕಾಣಿಸಬಹುದು."),
    "Leaf Spot": ("Small, separate spots may be visible on the leaf surface.", "ಎಲೆಯ ಮೇಲ್ಮೈಯಲ್ಲಿ ಸಣ್ಣ ಪ್ರತ್ಯೇಕ ಕಲೆಗಳು ಕಾಣಿಸಬಹುದು."),
    "Pest Damage": ("Chewed edges, holes, stippling or other feeding marks may be visible.", "ಅಂಚು ಕಚ್ಚಿದ ಗುರುತುಗಳು, ರಂಧ್ರಗಳು ಅಥವಾ ಇತರ ತಿನ್ನುವ ಗುರುತುಗಳು ಕಾಣಿಸಬಹುದು."),
}

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "local-demo-change-me")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
_model = None
_model_lock = Lock()
_leaf_detector = None
_leaf_detector_lock = Lock()
_prediction_lock = Lock()


@app.get("/manifest.webmanifest")
def manifest():
    return send_from_directory(ROOT, "manifest.webmanifest", mimetype="application/manifest+json")


@app.get("/service-worker.js")
def service_worker():
    response = send_from_directory(ROOT, "service-worker.js", mimetype="application/javascript")
    response.headers["Service-Worker-Allowed"] = "/"
    return response


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
            filename TEXT NOT NULL, label TEXT NOT NULL, confidence REAL NOT NULL)""")


def get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                if not MODEL_PATH.exists():
                    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
                import tensorflow as tf
                model = tf.keras.models.load_model(MODEL_PATH, compile=False)
                if int(model.output_shape[-1]) != len(CLASSES):
                    raise ValueError(f"Model output count does not match the {len(CLASSES)} Arabian Jasmine classes.")
                _model = model
    return _model


def get_leaf_detector():
    global _leaf_detector
    if _leaf_detector is None:
        with _leaf_detector_lock:
            if _leaf_detector is None:
                if not LEAF_DETECTOR_PATH.exists():
                    raise FileNotFoundError(
                        f"Leaf gate not found: {LEAF_DETECTOR_PATH}. "
                        "Train it with train_leaf_detector.py and labelled leaf/not_leaf folders."
                    )
                import tensorflow as tf
                detector = tf.keras.models.load_model(LEAF_DETECTOR_PATH, compile=False)
                if tuple(detector.input_shape[1:]) != (*IMAGE_SIZE, 3):
                    raise ValueError(f"Leaf gate input shape must be {(*IMAGE_SIZE, 3)}.")
                if int(detector.output_shape[-1]) != LEAF_GATE_CLASS_COUNT:
                    raise ValueError("Leaf gate must have exactly two outputs: leaf, not_leaf.")
                _leaf_detector = detector
    return _leaf_detector


def _release_model() -> None:
    global _model
    with _model_lock:
        loaded = _model is not None
        _model = None
    if loaded:
        import tensorflow as tf
        tf.keras.backend.clear_session()
        gc.collect()


def _release_leaf_detector() -> None:
    global _leaf_detector
    with _leaf_detector_lock:
        loaded = _leaf_detector is not None
        _leaf_detector = None
    if loaded:
        import tensorflow as tf
        tf.keras.backend.clear_session()
        gc.collect()


def recommend(label: str, lang: str) -> str:
    if label in ADVICE:
        return ADVICE[label][0 if lang == "en" else 1]
    if lang == "kn":
        return "ಬಾಧಿತ ಎಲೆಗಳನ್ನು ಪ್ರತ್ಯೇಕಿಸಿ, ಸಸ್ಯಗಳ ನಡುವೆ ಗಾಳಿಯ ಸಂಚಾರ ಸುಧಾರಿಸಿ ಮತ್ತು ತೇವ ಎಲೆಗಳ ಮೇಲೆ ಕೆಲಸ ಮಾಡುವುದನ್ನು ತಪ್ಪಿಸಿ. ರೋಗವನ್ನು ದೃಢಪಡಿಸಲು ಹಾಗೂ ಸೂಕ್ತ ಕ್ರಮಕ್ಕೆ ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ."
    return "Separate affected leaves, improve airflow, and avoid handling wet foliage. Confirm the disease and suitable management with a local agricultural extension officer before applying treatments."


def symptoms(label: str, lang: str) -> str:
    if label in SYMPTOMS:
        return SYMPTOMS[label][0 if lang == "en" else 1]
    if lang == "kn":
        return "ಈ ವರ್ಗಕ್ಕೆ ಹೊಂದುವ ಎಲೆ ಮಾದರಿಯನ್ನು ಗುರುತಿಸಲಾಗಿದೆ. ಲಕ್ಷಣಗಳ ದೃಢೀಕರಣಕ್ಕಾಗಿ ಎಲೆಯ ಎರಡೂ ಬದಿಗಳನ್ನು ಮತ್ತು ಹತ್ತಿರದ ಸಸ್ಯಗಳನ್ನು ಪರಿಶೀಲಿಸಿ."
    return "The image matched this leaf-condition class. Check both leaf surfaces and nearby plants to confirm visible symptoms."


def product_searches(label: str) -> list[dict[str, str]]:
    if label in {"Healthy", "Initial Stage"}:
        return []
    query = quote_plus(f"Arabian jasmine {label} plant care")
    return [
        {"name": "Amazon India", "url": f"https://www.amazon.in/s?k={query}"},
        {"name": "Flipkart", "url": f"https://www.flipkart.com/search?q={query}"},
        {"name": "AgriBegri", "url": f"https://agribegri.com/search?q={query}"},
    ]


def chat_answer(message: str, label: str, lang: str) -> str:
    q = message.casefold()
    if any(word in q for word in ("symptom", "ಲಕ್ಷಣ", "ಹೇಗೆ ಕಾಣ", "ಏನು ರೋಗ")):
        return symptoms(label, lang)
    if any(word in q for word in ("medicine", "product", "chemical", "spray", "ಮದ್ದು", "ಔಷಧ", "ಸಿಂಪಡ", "ಔಷಧಿ")):
        return ("ಮಾದರಿಯ ಊಹೆಯ ಆಧಾರದ ಮೇಲೆ ಮದ್ದು ಬಳಸಬೇಡಿ. ಅರೇಬಿಯನ್ ಮಲ್ಲಿಗೆಗೆ ಸೂಕ್ತವಾದ ಕ್ರಮವನ್ನು ಸ್ಥಳೀಯ ತೋಟಗಾರಿಕೆ ತಜ್ಞರಿಂದ ದೃಢಪಡಿಸಿ; ಯಾವುದೇ ಉತ್ಪನ್ನದ ಲೇಬಲ್ ಮತ್ತು ಬಳಕೆ ಸೂಚನೆಗಳನ್ನು ಅನುಸರಿಸಿ." if lang == "kn" else "Do not choose a treatment from the model's match alone. Ask a local horticulture expert to confirm a suitable option for Arabian Jasmine, and follow any product label and directions.")
    if any(word in q for word in ("solution", "treat", "control", "prevent", "what should i do", "do now", "next step", "how to manage", "ಪರಿಹಾರ", "ನಿಯಂತ್ರಣ", "ತಡೆ", "ಏನು ಮಾಡ", "ಚಿಕಿತ್ಸೆ")):
        return recommend(label, lang)
    if any(word in q for word in ("spread", "contagious", "ಹರಡ", "ಸೋಂಕು")):
        return ("ಬಾಧಿತ ಎಲೆಗಳನ್ನು ಮುಟ್ಟಿದ ನಂತರ ಕೈ ಮತ್ತು ಉಪಕರಣಗಳನ್ನು ಸ್ವಚ್ಛಗೊಳಿಸಿ. ತೇವ ಸಸ್ಯಗಳ ನಡುವೆ ಕೆಲಸ ಮಾಡುವುದನ್ನು ತಪ್ಪಿಸಿ, ಹತ್ತಿರದ ಸಸ್ಯಗಳನ್ನೂ ಪರಿಶೀಲಿಸಿ. ಇದು ಸಾಂಕ್ರಾಮಿಕವೇ ಎಂಬುದನ್ನು ಸ್ಥಳೀಯ ತಜ್ಞರಿಂದ ದೃಢಪಡಿಸಿ." if lang == "kn" else "Clean hands and tools after handling affected leaves, avoid working among wet plants, and check nearby plants. Ask a local expert to confirm how this condition spreads in your crop.")
    return ("ನಿಮ್ಮ ಪ್ರಶ್ನೆಯನ್ನು ಸ್ವಲ್ಪ ವಿವರಿಸಿ — ಲಕ್ಷಣಗಳು ಅಥವಾ ಮುಂದಿನ ಕ್ರಮದ ಬಗ್ಗೆ ಕೇಳಬಹುದು. ಮಾದರಿಯ ಊಹೆ ಮಾತ್ರದಿಂದ ಔಷಧ ಪ್ರಮಾಣ ಹೇಳುವುದು ಸುರಕ್ಷಿತವಲ್ಲ." if lang == "kn" else "Could you be more specific? Ask about symptoms or next steps. A model prediction alone is not enough to safely recommend a chemical dose.")


def describe(label: str, lang: str) -> tuple[str, str]:
    kannada = {
        "Anthracnose": "ಆಂಥ್ರಾಕ್ನೋಸ್",
        "Chlorosis": "ಎಲೆ ಹಳದಿಯಾಗುವಿಕೆ",
        "Dried Leaf": "ಒಣಗಿದ ಎಲೆ",
        "Healthy": "ಆರೋಗ್ಯಕರ",
        "Initial Stage": "ಆರಂಭಿಕ ಹಂತ",
        "Leaf Blight": "ಎಲೆ ಅಂಗಮಾರಿ",
        "Leaf Spot": "ಎಲೆ ಚುಕ್ಕೆ",
        "Pest Damage": "ಕೀಟ ಹಾನಿ",
    }
    return f"Arabian Jasmine — {label}", f"ಅರೇಬಿಯನ್ ಮಲ್ಲಿಗೆ — {kannada[label]}"


@app.get("/")
def index():
    lang = "kn" if request.args.get("lang") == "kn" else "en"
    with sqlite3.connect(DB_PATH) as db:
        db.row_factory = sqlite3.Row
        placeholders = ",".join("?" for _ in CLASSES)
        history = db.execute(
            f"SELECT * FROM detections WHERE label IN ({placeholders}) ORDER BY id DESC LIMIT 8",
            CLASSES,
        ).fetchall()
    return render_template("index.html", lang=lang, history=history)


@app.post("/predict")
def predict():
    lang = "kn" if request.form.get("lang") == "kn" else "en"
    upload = request.files.get("leaf_image")
    if not upload or not upload.filename:
        flash("ದಯವಿಟ್ಟು ಎಲೆಯ ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ." if lang == "kn" else "Choose a leaf image to continue.", "error")
        return redirect(url_for("index", lang=lang))
    try:
        image = Image.open(upload.stream).convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    except (UnidentifiedImageError, OSError):
        flash("ಮಾನ್ಯವಾದ JPG ಅಥವಾ PNG ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ." if lang == "kn" else "Choose a valid JPG or PNG image.", "error")
        return redirect(url_for("index", lang=lang))

    batch = np.expand_dims(np.asarray(image, dtype=np.float32), 0)
    with _prediction_lock:
        detector = None
        try:
            detector = get_leaf_detector()
            gate_batch = np.asarray(detector.predict_on_batch(batch))
            if (
                gate_batch.shape != (1, LEAF_GATE_CLASS_COUNT)
                or not np.isfinite(gate_batch).all()
                or np.any(gate_batch < 0)
                or np.any(gate_batch > 1)
                or not np.allclose(gate_batch.sum(axis=1), 1.0, atol=1e-3)
            ):
                raise ValueError("Leaf gate returned invalid scores.")
            gate_scores = gate_batch[0]
            if (
                int(np.argmax(gate_scores)) != LEAF_CLASS_INDEX
                or gate_scores[LEAF_CLASS_INDEX] < LEAF_GATE_THRESHOLD
            ):
                flash(
                    "ಚಿತ್ರದಲ್ಲಿ ಸ್ಪಷ್ಟ ಎಲೆ ಕಾಣುತ್ತಿಲ್ಲ. ಒಂದು ಎಲೆಯನ್ನು ಹತ್ತಿರದಿಂದ, ಸರಳ ಹಿನ್ನೆಲೆಯ ಮೇಲೆ ಮತ್ತೆ ಚಿತ್ರಿಸಿ."
                    if lang == "kn"
                    else "We could not confirm a clear leaf in this photo. Retake it with one leaf in focus against a plain background.",
                    "error",
                )
                return redirect(url_for("index", lang=lang))
        except FileNotFoundError as exc:
            app.logger.warning("Leaf gate is not configured: %s", exc)
            flash(
                "ಎಲೆ ಪರಿಶೀಲನಾ ಮಾದರಿ ಇನ್ನೂ ತರಬೇತಿಯಾಗಿಲ್ಲ. ಮೊದಲು ಎಲೆ/ಎಲೆಯಲ್ಲದ ಚಿತ್ರಗಳಿಂದ ತರಬೇತಿ ನೀಡಿ."
                if lang == "kn"
                else "The leaf-check model is not trained yet. Train it first using labelled leaf and not_leaf images.",
                "error",
            )
            return redirect(url_for("index", lang=lang))
        except Exception as exc:
            app.logger.exception("Leaf gate failed")
            flash(
                ("ಎಲೆ ಪರಿಶೀಲನೆ ನಡೆಸಲಾಗಲಿಲ್ಲ: " if lang == "kn" else "Could not verify the leaf image: ") + str(exc),
                "error",
            )
            return redirect(url_for("index", lang=lang))
        finally:
            if detector is not None:
                del detector
                _release_leaf_detector()

        model = None
        try:
            model = get_model()
            scores = np.asarray(model.predict_on_batch(batch))[0]
        except Exception as exc:
            app.logger.exception("Model prediction failed")
            flash(("ಮಾದರಿಯನ್ನು ಲೋಡ್ ಮಾಡಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ: " if lang == "kn" else "Could not run the model: ") + str(exc), "error")
            return redirect(url_for("index", lang=lang))
        finally:
            if model is not None:
                del model
                _release_model()
    idx = int(np.argmax(scores))
    label = CLASSES[idx]
    confidence = float(scores[idx]) * 100
    display, display_kn = describe(label, lang)
    advice = recommend(label, lang)
    symptom_text = symptoms(label, lang)
    filename = Path(upload.filename).name[:180]
    with sqlite3.connect(DB_PATH) as db:
        db.execute("INSERT INTO detections(created_at,filename,label,confidence) VALUES(?,?,?,?)", (datetime.now().astimezone().isoformat(timespec="seconds"), filename, label, confidence))
    session["last_result"] = {"label": label, "confidence": confidence}
    return render_template("result.html", lang=lang, label=label, display=display, display_kn=display_kn, confidence=confidence, advice=advice, symptom_text=symptom_text, products=product_searches(label))


@app.get("/result")
def result():
    data = session.get("last_result")
    if not data or data.get("label") not in CLASSES:
        return redirect(url_for("index", lang=request.args.get("lang", "en")))
    lang = "kn" if request.args.get("lang") == "kn" else "en"
    label = data["label"]
    display, display_kn = describe(label, lang)
    return render_template("result.html", lang=lang, label=label, display=display, display_kn=display_kn, confidence=float(data["confidence"]), advice=recommend(label, lang), symptom_text=symptoms(label, lang), products=product_searches(label))


@app.post("/chat")
def chat():
    lang = "kn" if request.form.get("lang") == "kn" else "en"
    data = session.get("last_result") or {}
    label = data.get("label")
    if label not in CLASSES:
        return jsonify({"reply": "ದಯವಿಟ್ಟು ಮೊದಲು ಎಲೆಯ ಚಿತ್ರವನ್ನು ಪರಿಶೀಲಿಸಿ." if lang == "kn" else "Please analyze a leaf image first."}), 400
    message = request.form.get("message", "").strip()[:500]
    if not message:
        return jsonify({"reply": "ದಯವಿಟ್ಟು ನಿಮ್ಮ ಪ್ರಶ್ನೆಯನ್ನು ನಮೂದಿಸಿ." if lang == "kn" else "Please enter a question."}), 400
    return jsonify({"reply": chat_answer(message, label, lang)})


@app.errorhandler(413)
def too_large(_error):
    flash("ಚಿತ್ರದ ಗಾತ್ರ 8 MB ಮೀರಬಾರದು." if request.args.get("lang") == "kn" else "Image must be 8 MB or smaller.", "error")
    return redirect(url_for("index"))


init_db()

if __name__ == "__main__":
    app.run(debug=False)
