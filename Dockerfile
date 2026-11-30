FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .
COPY static ./static

EXPOSE 7860

# Honor the host's assigned port (Render sets $PORT); fall back to 7860 (HF Spaces).
CMD uvicorn server:app --host 0.0.0.0 --port ${PORT:-7860}
