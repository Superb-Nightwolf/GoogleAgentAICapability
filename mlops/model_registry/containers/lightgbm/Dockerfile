FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AIP_HTTP_PORT=8080 \
    AIP_HEALTH_ROUTE=/health \
    AIP_PREDICT_ROUTE=/predict \
    MODEL_FILENAME=model.pkl

# LightGBM's Linux wheel needs the GNU OpenMP runtime.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir --requirement requirements.txt

COPY server.py ./server.py

# The model is downloaded to a temporary directory, so the process does not
# need root access.
USER 10001

EXPOSE 8080

CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${AIP_HTTP_PORT:-8080} --workers 1 --threads 8 --timeout 0 server:app"]
