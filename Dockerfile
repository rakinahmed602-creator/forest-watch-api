FROM python:3.11-slim

WORKDIR /app

# System library needed by rasterio (map tools)
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch keeps the image small, then the other libraries
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY models ./models

# Render gives the port in $PORT (10000 by default)
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}"]
