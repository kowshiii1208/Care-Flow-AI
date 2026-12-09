# Stage 1: Build React + TypeScript + Tailwind frontend
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python FastAPI + Forecasting Runtime
FROM python:3.13-slim
WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend ./backend
COPY scripts ./scripts
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Generate reproducible current-period synthetic dataset & chronological benchmarks
RUN mkdir -p data/synthetic \
    && python scripts/generate_synthetic_data.py --days 365 --seed 42 \
    && python scripts/run_forecast_eval.py --eval-split test --max-origins 5

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --app-dir /app/backend --host 0.0.0.0 --port ${PORT:-8000}"]
