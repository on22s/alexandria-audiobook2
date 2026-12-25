# Python 3.12. The default runs every card from the Titan V to the RTX 50, also with
# an older driver. No image of PyTorch 2.14.1 does: CUDA 12.6 has no RTX 50, and 13.0
# has no Titan V and needs driver 580. PyTorch 2.11 and 2.12 refuse the setuptools of
# requirements.txt. A GTX 900 or GTX 10 needs 2.14.1-cuda12.6 (see README.md).
ARG ALEXANDRIA_PYTORCH=2.10.0-cuda12.8
FROM pytorch/pytorch:${ALEXANDRIA_PYTORCH}-cudnn9-runtime

WORKDIR /alexandria

# Install system dependencies for audio processing (soundfile wheels bundle libsndfile).
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies. The image uses the Python of Ubuntu, and pip
# changes that one only with this setting. requirements.txt has what qwen-tts
# needs. Without --no-deps, it brings gradio and an older Pillow.
ENV PIP_BREAK_SYSTEM_PACKAGES=1
COPY app/requirements.txt app/constraints-fastapi.txt /alexandria/app/
RUN pip install --no-cache-dir -r app/requirements.txt && \
    pip install --no-cache-dir --no-deps qwen-tts==0.1.1

# Copy application code
COPY app/ /alexandria/app/
COPY default_prompts.txt review_prompts.txt persona_prompts.txt /alexandria/
COPY alexandria_alignment.py alexandria_file_lock.py alexandria_preparer_rocm_compatible.py \
     alexandria_run_manifest.py alexandria_zip_publication.py app_venv.py epub_html5.py epub_html5_helper.py gpu_stats.py llm_enricher.py \
     /alexandria/
COPY tools/voice_lab/ /alexandria/tools/voice_lab/
COPY tools/prepare_librosa_cache.py /alexandria/tools/prepare_librosa_cache.py
COPY icon.png /alexandria/
COPY builtin_lora/ /alexandria/builtin_lora/

# Create directories for runtime data
RUN mkdir -p /alexandria/scripts \
    /alexandria/designed_voices \
    /alexandria/clone_voices \
    /alexandria/lora_models \
    /alexandria/lora_datasets \
    /alexandria/dataset_builder \
    /alexandria/app/uploads

RUN mkdir -p /alexandria/runtime

# Bind to 0.0.0.0 inside the container. This makes the app reachable from
# outside the container/host — if that network isn't trusted, enable the auth
# gate by passing -e ALEXANDRIA_AUTH_PASSWORD=... to `docker run` (see README).
# Reached by a domain name? Also pass -e ALEXANDRIA_ALLOWED_HOSTS=<name>, or
# the DNS-rebinding check refuses it (IPs and dotless names need nothing).
ENV ALEXANDRIA_HOST=0.0.0.0
ENV ALEXANDRIA_DATA_DIR=/alexandria/runtime
EXPOSE 4200

# Prepare librosa's numba cache in one process before the app starts (#3715).
# Run at container startup rather than during `docker build`, because numba's
# .nbc cache files are CPU-specific. Forward SIGTERM/SIGINT during preparation
# (sending SIGTERM on SIGINT too, since POSIX `&` ignores SIGINT), ignore
# preparation failures, and `exec` the app so Python stays PID 1.
CMD ["sh", "-c", "p=; trap '[ -n \"$p\" ] && kill -TERM \"$p\" 2>/dev/null; [ -n \"$p\" ] && wait \"$p\" 2>/dev/null; exit 143' TERM; trap '[ -n \"$p\" ] && kill -TERM \"$p\" 2>/dev/null; [ -n \"$p\" ] && wait \"$p\" 2>/dev/null; exit 130' INT; python tools/prepare_librosa_cache.py & p=$!; wait \"$p\" || true; trap - TERM INT; exec python app/app.py"]
