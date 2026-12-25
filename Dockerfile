FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

RUN groupadd --system routeops && useradd --system --gid routeops --create-home routeops

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY config/.env.example ./config/.env.example
COPY config/eval_cases.json ./config/eval_cases.json
COPY config/benchmark_cases.json ./config/benchmark_cases.json
COPY static ./static

RUN mkdir -p /app/data && chown -R routeops:routeops /app

USER routeops

VOLUME ["/app/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
