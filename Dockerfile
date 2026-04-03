FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY . /app/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      "pydantic>=2.7" \
      "fastapi>=0.115" \
      "uvicorn>=0.30" \
      "openenv-core>=0.2.2" \
      "httpx>=0.27" \
      "openai>=1.40.0"

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]