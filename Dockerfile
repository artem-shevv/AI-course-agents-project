FROM node:22-bookworm-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm AS backend
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
ENV TIKTOKEN_CACHE_DIR=/app/token-cache
RUN .venv/bin/python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"
COPY compass ./compass
COPY data ./data
ENV PATH="/app/.venv/bin:$PATH"

FROM backend AS app
COPY --from=frontend /frontend/dist /app/frontend/dist
EXPOSE 8080
CMD ["uvicorn", "compass.api:app", "--host", "0.0.0.0", "--port", "8080"]
