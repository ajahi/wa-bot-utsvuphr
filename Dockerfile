FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py privacy.html terms.html ./

# /data = SQLite queue + photos, /models = rembg's model (~170 MB, fetched on first use, kept in a volume)
RUN useradd -m bot && mkdir /data /models && chown bot /data /models
USER bot
ENV HOST=0.0.0.0 DB_PATH=/data/products.db U2NET_HOME=/models/u2net PYTHONUNBUFFERED=1

CMD ["python", "app.py"]
