FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY pyproject.toml requirements.txt README.md run.py ./
COPY src ./src
COPY knowledge_base ./knowledge_base
COPY sample_workspace ./sample_workspace

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8000

CMD ["python3", "run.py", "serve", "--host", "0.0.0.0", "--port", "8000"]
