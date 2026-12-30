FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY src/ ./src/

RUN mkdir -p /app/data/vector_store /tmp/huggingface && chmod -R 777 /app/data /tmp/huggingface
ENV HF_HOME=/tmp/huggingface
ENV VECTOR_STORE_PATH=/app/data/vector_store

EXPOSE 7860

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
