# Incremental: public read-only demo for Hugging Face Spaces (Docker SDK, free CPU hardware).
# Build context = the folder made by deploy/build_space.py (source + trained models + locked split).

# ---- 1. build the React app
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2. Python app
FROM python:3.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
COPY --from=web /web/dist ./frontend/dist

# The raw data is not redistributed: it is downloaded from the publisher and checked against the
# SHA-256 recorded when the models were trained, then processed exactly as in training.
RUN python -m ml.cli download --dataset hillstrom \
    && echo "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece  data/raw/hillstrom.csv" | sha256sum -c - \
    && python -c "from ml.data import build_processed, load_processed; from ml.split import load_split; df = build_processed('hillstrom'); load_split('hillstrom', df); print('locked split verified')" \
    && chown -R user:user /app

USER user
ENV INCREMENTAL_DEMO_MODE=1 \
    INCREMENTAL_DB_PATH=data/incremental.db \
    INCREMENTAL_MAX_PLANS_KEPT=200 \
    PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers"]
