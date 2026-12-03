FROM python:3.12-slim-bookworm AS system
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp XDG_CACHE_HOME=/tmp/cache
RUN apt-get update && apt-get install -y --no-install-recommends \
      libreoffice-writer ghostscript tesseract-ocr tesseract-ocr-rus tesseract-ocr-eng \
      fonts-dejavu-core fonts-liberation libgomp1 \
    && rm -rf /var/lib/apt/lists/*
FROM system AS runtime
WORKDIR /srv/doccompare
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && pip check
COPY app ./app
USER 10001:10001
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
