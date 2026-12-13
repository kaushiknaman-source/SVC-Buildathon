# Incremental: public read-only demo. Build context = repository root.
#   docker build -f deploy/Dockerfile -t incremental .   then   docker run -p 8000:8000 incremental
# Used by render.yaml (Render free web service); works on any Docker host.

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
# downloads and checks the public data, installs the model artefacts, verifies the locked split
RUN python deploy/prepare.py && chown -R user:user /app

USER user
ENV INCREMENTAL_DEMO_MODE=1 \
    INCREMENTAL_DB_PATH=data/incremental.db \
    INCREMENTAL_MAX_PLANS_KEPT=150 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers"]
