FROM python:3.11-slim

# Headless JDK skips 100+ GUI packages.
RUN apt-get update && apt-get install -y --no-install-recommends \
    default-jdk-headless ffmpeg git && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONPATH=/app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -m spacy download en_core_web_sm

COPY src/ src/
COPY analysis/ analysis/

CMD ["python", "src/run.py", "--help"]
