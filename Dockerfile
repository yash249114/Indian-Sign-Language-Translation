FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libespeak1 espeak-ng libportaudio2 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# CPU-only torch keeps the image small
RUN pip install --no-cache-dir torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
    && pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=8000
CMD uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT}
