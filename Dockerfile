FROM ghcr.io/astral-sh/uv:0.11.23 AS uv

FROM python:3.11-slim

COPY --from=uv /uv /uvx /bin/
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra api --extra demo --no-install-project

COPY config ./config
COPY sql ./sql
COPY src ./src
COPY demo ./demo
COPY .streamlit ./.streamlit
COPY prefect.yaml ./prefect.yaml

RUN uv sync --frozen --no-dev --extra api --extra demo
RUN mkdir -p data/warehouse outputs/models

EXPOSE 8000
CMD ["uvicorn", "news_intelligence.api:app", "--host", "0.0.0.0", "--port", "8000"]
