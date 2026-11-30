# Serves the AudioGuard API + UI. Configure AUDIOGUARD_CKPT_URL to a public GitHub Release model asset.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# CPU-only torch keeps the image small; remove the index flag if you need CUDA.
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY backend ./backend
COPY frontend ./frontend
COPY configs ./configs
RUN useradd -m app && chown -R app /app
USER app
ENV AUDIOGUARD_CKPT=/tmp/audioguard_best.pt
ENV AUDIOGUARD_DEVICE=cpu
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import os,urllib.request as u; p=os.getenv('PORT','8000'); u.urlopen(f'http://127.0.0.1:{p}/health')" || exit 1
CMD ["sh", "-c", "python -m uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
