FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES=-1 \
    OMP_NUM_THREADS=1 \
    TF_NUM_INTRAOP_THREADS=1 \
    TF_NUM_INTEROP_THREADS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY app.py manifest.webmanifest service-worker.js ./
COPY templates ./templates
COPY static ./static
COPY models/arabian_jasmine_model.keras ./models/arabian_jasmine_model.keras
COPY models/leaf_detector.keras ./models/leaf_detector.keras

EXPOSE 10000

CMD ["sh", "-c", "gunicorn --workers 1 --threads 1 --timeout 180 --bind 0.0.0.0:${PORT:-10000} app:app"]
