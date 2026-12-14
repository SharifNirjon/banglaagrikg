FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY bakg ./bakg
# data/ (sqlite db, raw dataset, indexes) lives on a mounted volume
RUN useradd -m app && mkdir -p /app/data /app/.cache && chown -R app /app
USER app
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "bakg.web:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
