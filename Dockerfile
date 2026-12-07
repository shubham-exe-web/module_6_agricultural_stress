FROM python:3.11-slim

LABEL org.opencontainers.image.title="Earth One Module 6 — Agricultural Stress Intelligence"
LABEL org.opencontainers.image.version="1.2.0"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.source="https://github.com/earth-one/module_6_agricultural_stress"

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

ENV PYTHONPATH=/app/src
CMD ["python3", "reproduce_paper.py", "--mode", "quick"]
