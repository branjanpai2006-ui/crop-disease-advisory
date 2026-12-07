"""AI-Based Crop Disease Detection and Intelligent Agricultural Advisory Framework."""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import quote_plus

import numpy as np
from flask import Flask, flash, jsonify, redirect, render_template, request, send_from_directory, session, url_for
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "history.sqlite3"
MODEL_PATH = Path(os.environ.get("PLANT_MODEL_PATH", ROOT / "models" / "plant_disease_recog_model_pwp.keras"))
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Background_without_leaves", "Blueberry___healthy", "Cherry___Powdery_mildew", "Cherry___healthy",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot", "Corn___Common_rust", "Corn___Northern_Leaf_Blight", "Corn___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy", "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy", "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy",
    "Soybean___healthy", "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
]

ADVICE = {
    "healthy": ("No disease pattern was identified in this image. Continue routine scouting and follow local crop care guidance.", "ಈ ಚಿತ್ರದಲ್ಲಿ ರೋಗದ ಲಕ್ಷಣಗಳು ಕಂಡುಬಂದಿಲ್ಲ. ನಿಯಮಿತವಾಗಿ ಬೆಳೆ ಪರಿಶೀಲಿಸಿ, ಸ್ಥಳೀಯ ಕೃಷಿ ಸಲಹೆಗಳನ್ನು ಅನುಸರಿಸಿ."),
    "Apple___Apple_scab": ("Remove fallen leaves and prune for airflow. Avoid overhead irrigation; ask a local extension officer about locally registered scab controls.", "ಉದುರಿದ ಎಲೆಗಳನ್ನು ತೆರವುಗೊಳಿಸಿ, ಗಾಳಿಯ ಸಂಚಾರಕ್ಕೆ ಕೊಂಬೆಗಳನ್ನು ಕತ್ತರಿಸಿ. ಮೇಲಿನಿಂದ ನೀರು ಹಾಕುವುದನ್ನು ತಪ್ಪಿಸಿ; ಸ್ಥಳೀಯವಾಗಿ ಅನುಮೋದಿತ ನಿಯಂತ್ರಣ ಕ್ರಮಗಳಿಗಾಗಿ ಕೃಷಿ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ."),
    "Apple___Black_rot": ("Prune out affected twigs and remove mummified fruit. Disinfect tools between cuts and avoid injuring branches.", "ಬಾಧಿತ ಕೊಂಬೆಗಳನ್ನು ಕತ್ತರಿಸಿ, ಒಣಗಿದ ಹಣ್ಣುಗಳನ್ನು ತೆಗೆದುಹಾಕಿ. ಕತ್ತರಿಸುವಾಗ ಉಪಕರಣಗಳನ್ನು ಸ್ವಚ್ಛಗೊಳಿಸಿ ಮತ್ತು ಕೊಂಬೆಗಳಿಗೆ ಗಾಯವಾಗದಂತೆ ನೋಡಿಕೊಳ್ಳಿ."),
    "Corn___Common_rust": ("Scout nearby plants and choose resistant varieties next season. Confirm the diagnosis before applying any crop protection product.", "ಹತ್ತಿರದ ಸಸ್ಯಗಳನ್ನೂ ಪರಿಶೀಲಿಸಿ; ಮುಂದಿನ ಋತುವಿನಲ್ಲಿ ನಿರೋಧಕ ತಳಿಗಳನ್ನು ಪರಿಗಣಿಸಿ. ಯಾವುದೇ ಬೆಳೆ ರಕ್ಷಣಾ ಉತ್ಪನ್ನ ಬಳಸುವ ಮೊದಲು ರೋಗವನ್ನು ದೃಢಪಡಿಸಿ."),
    "Corn___Northern_Leaf_Blight": ("Remove infected residue where practical and rotate crops. Seek local advice on resistant hybrids and disease management.", "ಸಾಧ್ಯವಾದಲ್ಲಿ ಸೋಂಕಿತ ಅವಶೇಷಗಳನ್ನು ತೆರವುಗೊಳಿಸಿ ಮತ್ತು ಬೆಳೆ ಪರಿವರ್ತನೆ ಮಾಡಿ. ನಿರೋಧಕ ತಳಿಗಳು ಮತ್ತು ನಿರ್ವಹಣೆಗೆ ಸ್ಥಳೀಯ ಸಲಹೆ ಪಡೆಯಿರಿ."),
    "Grape___Black_rot": ("Remove infected berries and leaf debris, improve canopy airflow, and avoid prolonged leaf wetness.", "ಸೋಂಕಿತ ಹಣ್ಣುಗಳು ಮತ್ತು ಎಲೆ ಅವಶೇಷಗಳನ್ನು ತೆಗೆದುಹಾಕಿ, ಗಾಳಿಯ ಸಂಚಾರ ಹೆಚ್ಚಿಸಿ ಮತ್ತು ಎಲೆಗಳು ದೀರ್ಘಕಾಲ ತೇವವಾಗಿರುವುದನ್ನು ತಪ್ಪಿಸಿ."),
    "Orange___Haunglongbing_(Citrus_greening)": ("This serious citrus condition needs expert confirmation. Contact your local agricultural department promptly; do not move suspected planting material.", "ಇದು ಗಂಭೀರ ಸಿಟ್ರಸ್ ಸಮಸ್ಯೆಯಾಗಿರಬಹುದು; ತಜ್ಞರಿಂದ ದೃಢೀಕರಣ ಪಡೆಯಿರಿ. ತಕ್ಷಣ ಸ್ಥಳೀಯ ಕೃಷಿ ಇಲಾಖೆಯನ್ನು ಸಂಪರ್ಕಿಸಿ; ಶಂಕಿತ ನೆಡುವ ವಸ್ತುಗಳನ್ನು ಸ್ಥಳಾಂತರಿಸಬೇಡಿ."),
    "Potato___Early_blight": ("Remove affected foliage where feasible, rotate away from potato and tomato, and water at soil level. Ask an extension officer about locally approved management.", "ಸಾಧ್ಯವಾದಲ್ಲಿ ಬಾಧಿತ ಎಲೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ, ಆಲೂಗಡ್ಡೆ ಮತ್ತು ಟೊಮೇಟೊ ಬೆಳೆಗಳಿಂದ ಪರಿವರ್ತನೆ ಮಾಡಿ, ಮಣ್ಣಿನ ಮಟ್ಟದಲ್ಲಿ ನೀರು ಹಾಕಿ. ಅನುಮೋದಿತ ನಿರ್ವಹಣೆಗೆ ಕೃಷಿ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ."),
    "Potato___Late_blight": ("Late blight can spread quickly. Isolate affected plants where possible and get prompt local expert advice before taking treatment action.", "ತಡವಾದ ಅಂಗಮಾರಿ ವೇಗವಾಗಿ ಹರಡಬಹುದು. ಸಾಧ್ಯವಾದಲ್ಲಿ ಬಾಧಿತ ಸಸ್ಯಗಳನ್ನು ಪ್ರತ್ಯೇಕಿಸಿ, ಚಿಕಿತ್ಸೆಗಿಂತ ಮೊದಲು ತಕ್ಷಣ ಸ್ಥಳೀಯ ತಜ್ಞರ ಸಲಹೆ ಪಡೆಯಿರಿ."),
    "Tomato___Early_blight": ("Remove lower affected leaves, mulch to reduce soil splash, rotate crops, and water near the soil rather than over foliage.", "ಕೆಳಗಿನ ಬಾಧಿತ ಎಲೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ, ಮಣ್ಣು ಚಿಮ್ಮುವುದನ್ನು ಕಡಿಮೆ ಮಾಡಲು ಮಲ್ಚ್ ಬಳಸಿ, ಬೆಳೆ ಪರಿವರ್ತನೆ ಮಾಡಿ ಮತ್ತು ಎಲೆಗಳ ಮೇಲೆ ನೀರು ಹಾಕಬೇಡಿ."),
    "Tomato___Late_blight": ("This disease may spread rapidly. Avoid handling wet plants, limit movement through the crop, and consult a local extension officer promptly.", "ಈ ರೋಗ ವೇಗವಾಗಿ ಹರಡಬಹುದು. ತೇವ ಸಸ್ಯಗಳನ್ನು ಮುಟ್ಟಬೇಡಿ, ಹೊಲದಲ್ಲಿ ಸಂಚಾರ ಕಡಿಮೆ ಮಾಡಿ ಮತ್ತು ತಕ್ಷಣ ಕೃಷಿ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ."),
    "Tomato___Bacterial_spot": ("Avoid working among wet plants, clean tools, remove badly affected debris, and use clean seed or transplants.", "ತೇವ ಸಸ್ಯಗಳ ನಡುವೆ ಕೆಲಸ ಮಾಡುವುದನ್ನು ತಪ್ಪಿಸಿ, ಉಪಕರಣಗಳನ್ನು ಸ್ವಚ್ಛಗೊಳಿಸಿ, ತೀವ್ರವಾಗಿ ಬಾಧಿತ ಅವಶೇಷಗಳನ್ನು ತೆಗೆದುಹಾಕಿ ಮತ್ತು ಸ್ವಚ್ಛ ಬೀಜ/ಸಸಿಗಳನ್ನು ಬಳಸಿ."),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("Check for whiteflies and symptoms on nearby plants. Remove severely affected plants only after confirmation and seek local integrated pest management advice.", "ಬಿಳಿ ನೊಣಗಳಿವೆಯೇ ಮತ್ತು ಹತ್ತಿರದ ಸಸ್ಯಗಳ ಲಕ್ಷಣಗಳನ್ನೂ ಪರಿಶೀಲಿಸಿ. ದೃಢೀಕರಣದ ನಂತರ ತೀವ್ರವಾಗಿ ಬಾಧಿತ ಸಸ್ಯಗಳನ್ನು ತೆಗೆದುಹಾಕಿ; ಸಮಗ್ರ ಕೀಟ ನಿರ್ವಹಣೆಗೆ ಸ್ಥಳೀಯ ಸಲಹೆ ಪಡೆಯಿರಿ."),
    "Squash___Powdery_mildew": ("Improve spacing and airflow, remove heavily affected leaves, and avoid excess nitrogen. Confirm locally suitable controls with an extension officer.", "ಸಸ್ಯಗಳ ನಡುವೆ ಅಂತರ ಮತ್ತು ಗಾಳಿಯ ಸಂಚಾರ ಹೆಚ್ಚಿಸಿ, ತೀವ್ರವಾಗಿ ಬಾಧಿತ ಎಲೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ, ಅತಿಯಾದ ಸಾರಜನಕ ತಪ್ಪಿಸಿ. ಸೂಕ್ತ ನಿಯಂತ್ರಣ ಕ್ರಮಕ್ಕೆ ಕೃಷಿ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ."),
}
SYMPTOMS = {
    "Apple___Apple_scab": ("Olive to dark, scabby spots on leaves or fruit.", "ಎಲೆ ಅಥವಾ ಹಣ್ಣಿನ ಮೇಲೆ ಆಲಿವ್ ಬಣ್ಣದಿಂದ ಕಪ್ಪು ಬಣ್ಣದ ಒರಟು ಕಲೆಗಳು."),
    "Apple___Black_rot": ("Dark leaf lesions or shriveled, mummified fruit may occur.", "ಎಲೆಗಳ ಮೇಲೆ ಕಪ್ಪು ಗಾಯಗಳು ಅಥವಾ ಒಣಗಿ ಸುಕ್ಕಾದ ಹಣ್ಣುಗಳು ಕಾಣಿಸಬಹುದು."),
    "Corn___Common_rust": ("Raised reddish-brown pustules may appear on leaf surfaces.", "ಎಲೆಗಳ ಮೇಲ್ಮೈಯಲ್ಲಿ ಕೆಂಪು-ಕಂದು ಬಣ್ಣದ ಉಬ್ಬಿದ ಗುಳ್ಳೆಗಳು ಕಾಣಿಸಬಹುದು."),
    "Corn___Northern_Leaf_Blight": ("Long, cigar-shaped tan lesions may develop on leaves.", "ಎಲೆಗಳ ಮೇಲೆ ಉದ್ದವಾದ, ಸಿಗಾರ್ ಆಕಾರದ ಕಂದು ಗಾಯಗಳು ಕಾಣಿಸಬಹುದು."),
    "Potato___Early_blight": ("Older leaves may show brown lesions with concentric rings.", "ಹಳೆಯ ಎಲೆಗಳಲ್ಲಿ ಕೇಂದ್ರೀಕೃತ ವಲಯಗಳಿರುವ ಕಂದು ಗಾಯಗಳು ಕಾಣಿಸಬಹುದು."),
    "Potato___Late_blight": ("Dark, water-soaked lesions can expand quickly, sometimes with pale growth underneath.", "ನೀರಿನಿಂದ ತೇವವಾದಂತೆ ಕಾಣುವ ಕಪ್ಪು ಗಾಯಗಳು ವೇಗವಾಗಿ ಹರಡಬಹುದು; ಕೆಳಭಾಗದಲ್ಲಿ ಬಿಳಿ ಬೆಳವಣಿಗೆ ಇರಬಹುದು."),
    "Tomato___Early_blight": ("Lower leaves may show brown, target-like rings and yellowing.", "ಕೆಳಗಿನ ಎಲೆಗಳಲ್ಲಿ ಗುರಿಯಂತಿರುವ ಕಂದು ವಲಯಗಳು ಮತ್ತು ಹಳದಿಯಾಗುವಿಕೆ ಕಾಣಿಸಬಹುದು."),
    "Tomato___Late_blight": ("Irregular dark, water-soaked patches may spread on leaves and stems.", "ಎಲೆ ಮತ್ತು ಕಾಂಡಗಳಲ್ಲಿ ಅಸಮ ಕಪ್ಪು, ನೀರಿನಿಂದ ತೇವವಾದಂತೆ ಕಾಣುವ ಚುಕ್ಕೆಗಳು ಹರಡಬಹುದು."),
    "Tomato___Bacterial_spot": ("Small dark, sometimes raised spots may appear on leaves or fruit.", "ಎಲೆ ಅಥವಾ ಹಣ್ಣಿನ ಮೇಲೆ ಸಣ್ಣ ಕಪ್ಪು, ಕೆಲವೊಮ್ಮೆ ಉಬ್ಬಿದ ಕಲೆಗಳು ಕಾಣಿಸಬಹುದು."),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("Leaves may yellow, curl upward, and show stunted new growth.", "ಎಲೆಗಳು ಹಳದಿಯಾಗಿ ಮೇಲಕ್ಕೆ ಮುದುಡಬಹುದು; ಹೊಸ ಬೆಳವಣಿಗೆ ಕುಂಠಿತವಾಗಬಹುದು."),
    "Squash___Powdery_mildew": ("White powder-like patches may spread across leaf surfaces.", "ಎಲೆಗಳ ಮೇಲ್ಮೈಯಲ್ಲಿ ಬಿಳಿ ಪುಡಿಯಂತಿರುವ ಕಲೆಗಳು ಹರಡಬಹುದು."),
}

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "local-demo-change-me")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
_model = None
_model_lock = Lock()
_model_warmup_lock = Lock()
_model_warmup_started = False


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
                    raise ValueError("Model output count does not match the 39 class labels.")
                model.predict_on_batch(np.zeros((1, 160, 160, 3), dtype=np.float32))
                _model = model
    return _model


def _warm_model() -> None:
    try:
        get_model()
    except Exception:
        app.logger.exception("Model warmup failed")


def start_model_warmup() -> None:
    global _model_warmup_started
    with _model_warmup_lock:
        if not _model_warmup_started:
            _model_warmup_started = True
            Thread(target=_warm_model, name="model-warmup", daemon=True).start()


def recommend(label: str, lang: str) -> str:
    if label == "Background_without_leaves":
        return ("Retake the photo with one whole leaf in focus, in natural light, against a simple background." if lang == "en" else "ಸರಳ ಹಿನ್ನೆಲೆಯ ಮುಂದೆ, ನೈಸರ್ಗಿಕ ಬೆಳಕಿನಲ್ಲಿ, ಒಂದು ಸಂಪೂರ್ಣ ಎಲೆಯನ್ನು ಸ್ಪಷ್ಟವಾಗಿ ಕಾಣುವಂತೆ ಮತ್ತೆ ಫೋಟೋ ತೆಗೆಯಿರಿ.")
    healthy = label.lower().endswith("healthy")
    if healthy:
        return ADVICE["healthy"][0 if lang == "en" else 1]
    if label in ADVICE:
        return ADVICE[label][0 if lang == "en" else 1]
    if lang == "kn":
        return "ಬಾಧಿತ ಎಲೆಗಳನ್ನು ಪ್ರತ್ಯೇಕಿಸಿ, ಸಸ್ಯಗಳ ನಡುವೆ ಗಾಳಿಯ ಸಂಚಾರ ಸುಧಾರಿಸಿ ಮತ್ತು ತೇವ ಎಲೆಗಳ ಮೇಲೆ ಕೆಲಸ ಮಾಡುವುದನ್ನು ತಪ್ಪಿಸಿ. ರೋಗವನ್ನು ದೃಢಪಡಿಸಲು ಹಾಗೂ ಸೂಕ್ತ ಕ್ರಮಕ್ಕೆ ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ."
    return "Separate affected leaves, improve airflow, and avoid handling wet foliage. Confirm the disease and suitable management with a local agricultural extension officer before applying treatments."


def symptoms(label: str, lang: str) -> str:
    if label == "Background_without_leaves":
        return ("The image did not contain a clear supported leaf." if lang == "en" else "ಚಿತ್ರದಲ್ಲಿ ಮಾದರಿಗೆ ಹೊಂದುವ ಸ್ಪಷ್ಟ ಎಲೆ ಕಂಡುಬಂದಿಲ್ಲ.")
    if label.lower().endswith("healthy"):
        return "No clear disease symptoms were identified by the model." if lang == "en" else "ಮಾದರಿಯು ಸ್ಪಷ್ಟ ರೋಗ ಲಕ್ಷಣಗಳನ್ನು ಗುರುತಿಸಿಲ್ಲ."
    if label in SYMPTOMS:
        return SYMPTOMS[label][0 if lang == "en" else 1]
    if lang == "kn":
        return "ಈ ವರ್ಗಕ್ಕೆ ಹೊಂದುವ ಎಲೆ ಮಾದರಿಯನ್ನು ಗುರುತಿಸಲಾಗಿದೆ. ಲಕ್ಷಣಗಳ ದೃಢೀಕರಣಕ್ಕಾಗಿ ಎಲೆಯ ಎರಡೂ ಬದಿಗಳನ್ನು ಮತ್ತು ಹತ್ತಿರದ ಸಸ್ಯಗಳನ್ನು ಪರಿಶೀಲಿಸಿ."
    return "The image matched this disease class. Check both leaf surfaces and nearby plants to confirm visible symptoms."


def product_searches(label: str) -> list[dict[str, str]]:
    if label.lower().endswith("healthy") or label == "Background_without_leaves":
        return []
    crop, disease = label.split("___", 1)
    query = quote_plus(f"{crop.replace('_', ' ')} {disease.replace('_', ' ')} crop protection")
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
        return ("ನಿಮ್ಮ ಬೆಳೆ ಮತ್ತು ರೋಗಕ್ಕೆ ಸರಿಹೊಂದುವ ಉತ್ಪನ್ನಗಳನ್ನು ಹುಡುಕಲು ಕೆಳಗಿನ ಅಂಗಡಿ ಲಿಂಕ್‌ಗಳನ್ನು ಬಳಸಿ. ಖರೀದಿಸುವ ಮೊದಲು ಲೇಬಲ್‌ನಲ್ಲಿ ನಿಮ್ಮ ಬೆಳೆ ಮತ್ತು ರೋಗಕ್ಕೆ ಅನುಮತಿ ಇದೆಯೇ ಪರಿಶೀಲಿಸಿ; ಪ್ರಮಾಣ ಮತ್ತು ಕೊಯ್ಲಿಗೆ ಮುಂಚಿನ ಅವಧಿಗೆ ಲೇಬಲ್/ಕೃಷಿ ಅಧಿಕಾರಿಯ ಸಲಹೆ ಅನುಸರಿಸಿ." if lang == "kn" else "Use the shop links below to look for products for this crop and disease. Before buying, check that the label covers your crop and disease; follow the label and local extension advice for dose and pre-harvest interval.")
    if any(word in q for word in ("solution", "treat", "control", "prevent", "what should i do", "do now", "next step", "how to manage", "ಪರಿಹಾರ", "ನಿಯಂತ್ರಣ", "ತಡೆ", "ಏನು ಮಾಡ", "ಚಿಕಿತ್ಸೆ")):
        return recommend(label, lang)
    if any(word in q for word in ("spread", "contagious", "ಹರಡ", "ಸೋಂಕು")):
        return ("ಬಾಧಿತ ಎಲೆಗಳನ್ನು ಮುಟ್ಟಿದ ನಂತರ ಕೈ ಮತ್ತು ಉಪಕರಣಗಳನ್ನು ಸ್ವಚ್ಛಗೊಳಿಸಿ. ತೇವ ಸಸ್ಯಗಳ ನಡುವೆ ಕೆಲಸ ಮಾಡುವುದನ್ನು ತಪ್ಪಿಸಿ, ಹತ್ತಿರದ ಸಸ್ಯಗಳನ್ನೂ ಪರಿಶೀಲಿಸಿ. ಇದು ಸಾಂಕ್ರಾಮಿಕವೇ ಎಂಬುದನ್ನು ಸ್ಥಳೀಯ ತಜ್ಞರಿಂದ ದೃಢಪಡಿಸಿ." if lang == "kn" else "Clean hands and tools after handling affected leaves, avoid working among wet plants, and check nearby plants. Ask a local expert to confirm how this condition spreads in your crop.")
    return ("ನಿಮ್ಮ ಪ್ರಶ್ನೆಯನ್ನು ಸ್ವಲ್ಪ ವಿವರಿಸಿ — ಲಕ್ಷಣಗಳು, ಪರಿಹಾರ, ಅಥವಾ ಉತ್ಪನ್ನ ಹುಡುಕಾಟದ ಬಗ್ಗೆ ಕೇಳಬಹುದು. ರೋಗದ ಊಹೆ ಮಾತ್ರದಿಂದ ಔಷಧ ಪ್ರಮಾಣ ಹೇಳುವುದು ಸುರಕ್ಷಿತವಲ್ಲ." if lang == "kn" else "Could you be more specific? Ask about symptoms, next steps, or finding a product. A model prediction alone is not enough to safely recommend a chemical dose.")


def describe(label: str, lang: str) -> tuple[str, str]:
    if label == "Background_without_leaves":
        return ("No supported leaf class", "ಈ ಮಾದರಿಗೆ ಹೊಂದುವ ಎಲೆ ಕಂಡುಬಂದಿಲ್ಲ")
    crop, disease = label.split("___", 1)
    crop = crop.replace(",_", " ").replace("_", " ")
    disease = disease.replace("_", " ").replace("  ", " ")
    pretty = f"{crop} — {disease}"
    kn_crops = {"Apple":"ಸೇಬು", "Blueberry":"ಬ್ಲೂಬೆರಿ", "Cherry":"ಚೆರ್ರಿ", "Corn":"ಮೆಕ್ಕೆಜೋಳ", "Grape":"ದ್ರಾಕ್ಷಿ", "Orange":"ಕಿತ್ತಳೆ", "Peach":"ಪೀಚ್", "Pepper, bell":"ದೊಣ್ಣೆ ಮೆಣಸಿನಕಾಯಿ", "Potato":"ಆಲೂಗಡ್ಡೆ", "Raspberry":"ರಾಸ್ಪ್ಬೆರಿ", "Soybean":"ಸೋಯಾಬೀನ್", "Squash":"ಸ್ಕ್ವ್ಯಾಶ್", "Strawberry":"ಸ್ಟ್ರಾಬೆರಿ", "Tomato":"ಟೊಮೇಟೊ"}
    kn_diseases = {
        "Apple___Apple_scab":"ಆಪಲ್ ಸ್ಕ್ಯಾಬ್ ರೋಗ", "Apple___Black_rot":"ಕಪ್ಪು ಕೊಳೆ ರೋಗ", "Apple___Cedar_apple_rust":"ಸೀಡರ್-ಆಪಲ್ ತುಕ್ಕು ರೋಗ", "Apple___healthy":"ಆರೋಗ್ಯಕರ",
        "Blueberry___healthy":"ಆರೋಗ್ಯಕರ", "Cherry___Powdery_mildew":"ಬೂದಿ ಶಿಲೀಂಧ್ರ ರೋಗ", "Cherry___healthy":"ಆರೋಗ್ಯಕರ",
        "Corn___Cercospora_leaf_spot Gray_leaf_spot":"ಎಲೆ ಚುಕ್ಕೆ ರೋಗ", "Corn___Common_rust":"ಸಾಮಾನ್ಯ ತುಕ್ಕು ರೋಗ", "Corn___Northern_Leaf_Blight":"ಉತ್ತರ ಎಲೆ ಅಂಗಮಾರಿ", "Corn___healthy":"ಆರೋಗ್ಯಕರ",
        "Grape___Black_rot":"ಕಪ್ಪು ಕೊಳೆ ರೋಗ", "Grape___Esca_(Black_Measles)":"ಎಸ್ಕಾ (ಕಪ್ಪು ದಡಾರ) ರೋಗ", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)":"ಎಲೆ ಅಂಗಮಾರಿ ರೋಗ", "Grape___healthy":"ಆರೋಗ್ಯಕರ",
        "Orange___Haunglongbing_(Citrus_greening)":"ಸಿಟ್ರಸ್ ಗ್ರೀನಿಂಗ್ ರೋಗ", "Peach___Bacterial_spot":"ಬ್ಯಾಕ್ಟೀರಿಯಾ ಎಲೆ ಚುಕ್ಕೆ ರೋಗ", "Peach___healthy":"ಆರೋಗ್ಯಕರ",
        "Pepper,_bell___Bacterial_spot":"ಬ್ಯಾಕ್ಟೀರಿಯಾ ಎಲೆ ಚುಕ್ಕೆ ರೋಗ", "Pepper,_bell___healthy":"ಆರೋಗ್ಯಕರ", "Potato___Early_blight":"ಆರಂಭಿಕ ಅಂಗಮಾರಿ", "Potato___Late_blight":"ತಡವಾದ ಅಂಗಮಾರಿ", "Potato___healthy":"ಆರೋಗ್ಯಕರ",
        "Raspberry___healthy":"ಆರೋಗ್ಯಕರ", "Soybean___healthy":"ಆರೋಗ್ಯಕರ", "Squash___Powdery_mildew":"ಬೂದಿ ಶಿಲೀಂಧ್ರ ರೋಗ", "Strawberry___Leaf_scorch":"ಎಲೆ ಸುಡು ರೋಗ", "Strawberry___healthy":"ಆರೋಗ್ಯಕರ",
        "Tomato___Bacterial_spot":"ಬ್ಯಾಕ್ಟೀರಿಯಾ ಎಲೆ ಚುಕ್ಕೆ ರೋಗ", "Tomato___Early_blight":"ಆರಂಭಿಕ ಅಂಗಮಾರಿ", "Tomato___Late_blight":"ತಡವಾದ ಅಂಗಮಾರಿ", "Tomato___Leaf_Mold":"ಎಲೆ ಬೂಸ್ಟ್ ರೋಗ", "Tomato___Septoria_leaf_spot":"ಸೆಪ್ಟೋರಿಯಾ ಎಲೆ ಚುಕ್ಕೆ ರೋಗ", "Tomato___Spider_mites Two-spotted_spider_mite":"ಜೇಡ ಹುಳುವಿನ ಬಾಧೆ", "Tomato___Target_Spot":"ಗುರಿ ಚುಕ್ಕೆ ರೋಗ", "Tomato___Tomato_Yellow_Leaf_Curl_Virus":"ಟೊಮೇಟೊ ಹಳದಿ ಎಲೆ ಮುದುಡುವ ವೈರಸ್", "Tomato___Tomato_mosaic_virus":"ಟೊಮೇಟೊ ಮೊಸಾಯಿಕ್ ವೈರಸ್", "Tomato___healthy":"ಆರೋಗ್ಯಕರ",
    }
    return pretty, f"{kn_crops.get(crop, crop)} — {kn_diseases.get(label, disease)}"


@app.get("/")
def index():
    start_model_warmup()
    lang = "kn" if request.args.get("lang") == "kn" else "en"
    with sqlite3.connect(DB_PATH) as db:
        db.row_factory = sqlite3.Row
        history = db.execute("SELECT * FROM detections ORDER BY id DESC LIMIT 8").fetchall()
    return render_template("index.html", lang=lang, history=history)


@app.post("/predict")
def predict():
    lang = "kn" if request.form.get("lang") == "kn" else "en"
    upload = request.files.get("leaf_image")
    if not upload or not upload.filename:
        flash("ದಯವಿಟ್ಟು ಎಲೆಯ ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ." if lang == "kn" else "Choose a leaf image to continue.", "error")
        return redirect(url_for("index", lang=lang))
    try:
        image = Image.open(upload.stream).convert("RGB").resize((160, 160))
    except (UnidentifiedImageError, OSError):
        flash("ಮಾನ್ಯವಾದ JPG ಅಥವಾ PNG ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ." if lang == "kn" else "Choose a valid JPG or PNG image.", "error")
        return redirect(url_for("index", lang=lang))
    try:
        batch = np.expand_dims(np.asarray(image, dtype=np.float32), 0)
        scores = np.asarray(get_model().predict_on_batch(batch))[0]
    except Exception as exc:
        app.logger.exception("Model prediction failed")
        flash(("ಮಾದರಿಯನ್ನು ಲೋಡ್ ಮಾಡಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ: " if lang == "kn" else "Could not run the model: ") + str(exc), "error")
        return redirect(url_for("index", lang=lang))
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
