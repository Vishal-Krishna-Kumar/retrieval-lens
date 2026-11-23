FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    RL_RESULTS_DIR=/app/docs/data RL_DATA_DIR=/app/data RL_DOCS_DIR=/app/docs
WORKDIR /app

COPY pyproject.toml README.md ./
COPY retrieval_lens ./retrieval_lens
RUN pip install --no-cache-dir . && useradd --create-home app && mkdir -p /app/data \
    && chown app /app/data
COPY docs ./docs

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
# Live search needs a dataset: `docker run -v $PWD/data:/app/data ...` or run
# `retrieval-lens download scifact` inside the container. The dashboard works without it.
CMD ["uvicorn", "retrieval_lens.api:app", "--host", "0.0.0.0", "--port", "8000"]
