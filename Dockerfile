FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    MODELS_DIR=/app/models SANTA_DOCKER=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg build-essential wget openssh-server procps nano \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && (pip uninstall -y onnxruntime || true) \
    && pip install --force-reinstall --no-deps "onnxruntime-gpu==1.32.0"

COPY download_models.sh .
RUN bash download_models.sh /app/models

COPY app.py start.sh setup_keys.sh ./
EXPOSE 7860 22
CMD ["bash", "/app/start.sh"]
