# Data Kitchen on Hugging Face Spaces (or any Docker host). See DEPLOY.md.
FROM python:3.12-slim

# ffmpeg lets the audio steps read M4A and AAC; libgomp is needed by scikit-learn and OpenCV.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run as user 1000, not root.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt requirements-hosted.txt ./
RUN pip install --no-cache-dir -r requirements-hosted.txt

COPY --chown=user . .

# Hosted mode: sign-in is required. The secrets (SECRET_KEY, ADMIN_EMAIL, ADMIN_PASSWORD) are
# set in the Space's settings, never in this file.
ENV DATA_KITCHEN_HOSTED=1 \
    DATA_KITCHEN_MAX_UPLOAD_MB=200 \
    DATA_KITCHEN_KEPT_RESULTS=10

EXPOSE 7860
# One worker, because loaded datasets are kept in that process's memory; threads share it.
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "8", "--timeout", "900", "ui.app:app"]
