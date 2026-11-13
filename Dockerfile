# syntax=docker/dockerfile:1

# TechRisk Compliance Desk: FastAPI backend + static web UI.
#
# The image holds the code, the Python packages and the two open-source models.
# It does NOT hold the MAS documents or the index built from them (MAS's terms of use
# don't allow republishing its content), so the image can be pushed to a public registry.
# At run time, mount a data/ folder that contains chunks.jsonl and chroma/ (see compose.yaml).

ARG PYTHON_VERSION=3.11.17
FROM python:${PYTHON_VERSION}-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Models live in a fixed, readable folder instead of a home directory.
    HF_HOME=/opt/hf \
    # Turn off Chroma's anonymous usage telemetry.
    ANONYMIZED_TELEMETRY=False

WORKDIR /app

# Non-root user that the app runs as.
ARG UID=10001
RUN adduser --disabled-password --gecos "" --home "/nonexistent" \
    --shell "/sbin/nologin" --no-create-home --uid "${UID}" appuser

# 1. CPU-only PyTorch. The default PyPI build for Linux bundles several GB of CUDA
#    libraries that this app never uses.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

# 2. The rest of the runtime dependencies (torch is already satisfied).
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=requirements.txt,target=requirements.txt \
    python -m pip install -r requirements.txt

# 3. Download the embedding model and re-ranker at build time, so the container
#    starts without fetching 1.3 GB. Override the model ids with build args if needed.
ARG EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
ARG RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('${EMBEDDING_MODEL}'); CrossEncoder('${RERANKER_MODEL}')" \
    && chmod -R a+rX /opt/hf
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL} \
    RERANKER_MODEL=${RERANKER_MODEL} \
    # The models are already here: never contact the Hugging Face Hub at run time.
    HF_HUB_OFFLINE=1

# 4. Application code, owned by the app user (Chroma needs to write to data/).
COPY --chown=appuser:appuser . .
RUN mkdir -p /app/data && chown appuser:appuser /app/data

USER appuser
EXPOSE 8000

# Model loading takes a while on first start, hence the long start period.
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
