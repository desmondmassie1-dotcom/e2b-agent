FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .
COPY index.html ./static/index.html

EXPOSE 7860

CMD uvicorn server:app --host 0.0.0.0 --port ${PORT:-7860}
