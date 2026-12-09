FROM python:3.12.9-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN pip install --no-cache-dir --timeout 120 --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu
COPY product/backend/requirements.txt /app/requirements.txt
# ForeFire needs Matplotlib. Use the official wheel directly to avoid fetching
# its large PyPI project index in limited networks (Linux amd64, CPython 3.12).
RUN pip install --no-cache-dir --timeout 120 -r /app/requirements.txt \
    'matplotlib @ https://files.pythonhosted.org/packages/c4/91/ba0ae1ff4b3f30972ad01cd4a8029e70a0ec3b8ea5be04764b128b66f763/matplotlib-3.10.3-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl#sha256=ed70453fd99733293ace1aec568255bc51c6361cb0da94fa5ebf0649fdb2150a'
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*
COPY modelo /workspace/modelo
COPY datos /workspace/datos
ENV PYTHONPATH=/workspace
COPY product/backend/app /app/app
COPY product/backend/scripts /app/scripts
RUN useradd --create-home --uid 10001 appuser && install -d -o appuser -g appuser /app/cache /app/models
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
