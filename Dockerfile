FROM node:26-slim AS dashboard
WORKDIR /src/dashboard
COPY dashboard/package*.json ./
RUN npm ci
COPY dashboard ./
COPY evals/results.json /src/evals/results.json
RUN npm run build

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-group evals
COPY gateway ./gateway
COPY --from=dashboard /src/dashboard/dist ./dashboard/dist
RUN useradd app && mkdir /data && chown app /data
USER app
ENV DB_PATH=/data/gateway.db PORT=8000
# One worker on purpose: rate limits, the budget and the cache live in memory.
CMD ["sh", "-c", "exec .venv/bin/uvicorn --factory gateway.app:app --host 0.0.0.0 --port $PORT"]
