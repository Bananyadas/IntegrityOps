FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

COPY . .

RUN pip install --upgrade pip && pip install uv
RUN uv sync --no-dev

EXPOSE 8000

CMD ["uv", "run", "server"]