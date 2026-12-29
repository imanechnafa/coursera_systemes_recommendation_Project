FROM python:3.11-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY artifacts ./artifacts
COPY scripts ./scripts
ENV ARTIFACT_DIR=/srv/artifacts PORT=7860 ETL_INTERVAL_MIN=30
RUN chmod 755 /srv/artifacts
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
