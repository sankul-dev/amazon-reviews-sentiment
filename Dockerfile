# Local "production" image for the API. Build after exporting a model to artifacts/bundle.
FROM python:3.12-slim
WORKDIR /app
COPY serving/requirements.txt serving/requirements-local.txt serving/
RUN pip install --no-cache-dir -r serving/requirements-local.txt gunicorn
COPY serving/ serving/
COPY artifacts/bundle/ artifacts/bundle/
ENV MODEL_DIR=/app/artifacts/bundle PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8000", "--chdir", "serving", "local_api:app"]
