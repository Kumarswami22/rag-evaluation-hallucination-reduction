FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/srv/storage/models \
    FASTEMBED_CACHE_PATH=/srv/storage/models

WORKDIR /srv

# onnxruntime and faiss need the OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app app
COPY config config
COPY datasets datasets
COPY scripts scripts

RUN useradd --create-home --uid 1000 rag \
    && mkdir -p storage reports \
    && chown -R rag:rag /srv
USER rag

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# One worker: indexes are files with a single writer. Scale up, not out.
CMD ["uvicorn", "app.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
