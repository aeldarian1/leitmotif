FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache \
    PORT=7860

# Hugging Face Spaces requires a non-root user (UID 1000)
RUN useradd -m -u 1000 user
WORKDIR /app

# Install lightweight CPU-only PyTorch first, then runtime dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
        "pandas>=2.0.0" \
        "numpy>=1.24.0" \
        "scipy>=1.10.0" \
        "pyarrow>=14.0.0" \
        "scikit-learn>=1.3.0" \
        "sentence-transformers>=2.6.0" \
        "huggingface-hub>=0.25.0" \
        "fastapi>=0.115.0" \
        "uvicorn>=0.30.0" \
        "joblib>=1.3.0"

COPY --chown=user:user app ./app
COPY --chown=user:user src ./src
COPY --chown=user:user reports ./reports

RUN mkdir -p /app/data/processed /app/data/embeddings /app/.hf_cache && \
    chown -R user:user /app

USER user

# Pre-cache Sentence-BERT encoder at build time for fast cold starts
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
