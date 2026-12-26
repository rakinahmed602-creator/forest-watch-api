FROM python:3.11-slim

# Hugging Face Spaces run as user 1000
RUN useradd -m -u 1000 user
WORKDIR /app

# CPU-only PyTorch keeps the image small, then the other libraries
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
