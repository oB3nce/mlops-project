FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN python -m pip install --no-cache-dir uv==0.12.10 \
    && uv sync --frozen --no-dev

COPY models/model.pkl models/run_id.txt ./models/
COPY reports/gate.json ./reports/gate.json
COPY model-store ./model-store

ARG MODEL_VERSION=candidate
ENV MODEL_PATH=/app/models/model.pkl \
    MODEL_VERSION=${MODEL_VERSION} \
    PATH=/app/.venv/bin:$PATH

EXPOSE 8000

CMD ["uvicorn", "mlops_project.api:app", "--host", "0.0.0.0", "--port", "8000"]
