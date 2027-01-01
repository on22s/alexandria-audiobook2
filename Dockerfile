# Python 3.12. The default runs every card from the Titan V to the RTX 50, also with
# an older driver. No image of PyTorch 2.14.1 does: CUDA 12.6 has no RTX 50, and 13.0
# has no Titan V and needs driver 580. PyTorch 2.11 and 2.12 refuse the setuptools of
# requirements.txt. A GTX 900 or GTX 10 needs 2.14.1-cuda12.6 (see README.md).
ARG ALEXANDRIA_PYTORCH=2.10.0-cuda12.8
FROM pytorch/pytorch:${ALEXANDRIA_PYTORCH}-cudnn9-runtime

WORKDIR /alexandria

# ffmpeg handles audio. util-linux supplies setpriv for the entrypoint.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg util-linux && \
    command -v setpriv && \
    rm -rf /var/lib/apt/lists/*

# Create a dedicated non-root user (UID/GID 1000 to match common Linux host
# bind-mount ownership; Ubuntu 24.04 ships a default account at 1000).
RUN existing_user="$(getent passwd 1000 | cut -d: -f1)" && \
    if [ -n "$existing_user" ]; then userdel -r "$existing_user" 2>/dev/null || true; fi && \
    if [ -n "$(getent passwd 1000)" ]; then userdel "$(getent passwd 1000 | cut -d: -f1)"; fi && \
    existing_group="$(getent group 1000 | cut -d: -f1)" && \
    if [ -n "$existing_group" ]; then groupdel "$existing_group"; fi && \
    groupadd --gid 1000 alexandria && \
    useradd --uid 1000 --gid 1000 --create-home --home-dir /var/lib/alexandria --shell /usr/sbin/nologin alexandria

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
     nanahoshi_alignment_text_match.py nanahoshi_epub_html_flow.py nanahoshi_epub_text_decode.py nanahoshi_epub_markup_cleanup.py nanahoshi_epub_navigation_text.py \
     alexandria_run_manifest.py alexandria_zip_publication.py app_venv.py epub_html5.py epub_html5_helper.py gpu_stats.py llm_enricher.py \
     _preparer_transformers_probe.py \
     zanoba_preparer_runtime.py zanoba_preparer_audio.py zanoba_preparer_transcription.py \
     zanoba_preparer_annotation.py zanoba_preparer_dataset.py \
     /alexandria/
COPY tools/voice_lab/ /alexandria/tools/voice_lab/
COPY tools/prepare_librosa_cache.py /alexandria/tools/prepare_librosa_cache.py
COPY icon.png /alexandria/
COPY builtin_lora/ /alexandria/builtin_lora/

# Create writable runtime data and cache directories for the non-root user.
# Application code under /alexandria/app stays root-owned and read-only.
RUN mkdir -p /alexandria/runtime/uploads \
    /alexandria/runtime/scripts \
    /alexandria/runtime/designed_voices \
    /alexandria/runtime/clone_voices \
    /alexandria/runtime/lora_models \
    /alexandria/runtime/lora_datasets \
    /alexandria/runtime/dataset_builder \
    /alexandria/runtime/preparer_output \
    /alexandria/runtime/voicelines \
    /alexandria/runtime/reports \
    /alexandria/runtime/logs/api \
    /alexandria/runtime/run_history \
    /alexandria/runtime/evaluation_reviews \
    /alexandria/config \
    /alexandria/cache/huggingface \
    /alexandria/cache/numba \
    /alexandria/cache/torch && \
    chown -R alexandria:alexandria /alexandria/runtime /alexandria/config /alexandria/cache /alexandria/builtin_lora

# Bind to 0.0.0.0 inside the container. This makes the app reachable from
# outside the container/host — if that network isn't trusted, enable the auth
# gate by passing -e ALEXANDRIA_AUTH_PASSWORD=... to `docker run` (see README).
# Reached by a domain name? Also pass -e ALEXANDRIA_ALLOWED_HOSTS=<name>, or
# the DNS-rebinding check refuses it (IPs and dotless names need nothing).
ENV ALEXANDRIA_HOST=0.0.0.0
ENV ALEXANDRIA_DATA_DIR=/alexandria/runtime
ENV HF_HOME=/alexandria/cache/huggingface
ENV NUMBA_CACHE_DIR=/alexandria/cache/numba
ENV NUMBA_CPU_NAME=generic
ENV TORCH_HOME=/alexandria/cache/torch
EXPOSE 4200

# Compose can mount new folders or older files owned by root over the image's
# writable folders. Change only mismatched owners and leave symlink targets
# alone. Run chown from each matched directory so it does not look up parent
# paths again. Drop privileges before both cache preparation and the app.
ENTRYPOINT ["sh", "-c", "uid=$(id -u) || exit 1; if [ \"$uid\" = 0 ]; then \
    PATH=/usr/bin:/bin find /alexandria/runtime /alexandria/config /alexandria/cache ! -user alexandria -execdir chown -h alexandria:alexandria {} + || echo 'Could not give all data files to alexandria (UID 1000).' >&2; \
    export HOME=/var/lib/alexandria; \
    exec setpriv --reuid=alexandria --regid=alexandria --init-groups \"$@\"; \
    fi; exec \"$@\"", "entrypoint"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import base64, os, sys, urllib.request; port = os.environ.get('ALEXANDRIA_PORT') or '4200'; req = urllib.request.Request(f'http://127.0.0.1:{port}/api/status/version'); pw = os.environ.get('ALEXANDRIA_AUTH_PASSWORD', ''); req.add_header('Authorization', 'Basic ' + base64.b64encode((os.environ.get('ALEXANDRIA_AUTH_USERNAME', 'alexandria') + ':' + pw).encode('utf-8')).decode('ascii')) if pw else None; opener = urllib.request.build_opener(urllib.request.ProxyHandler({})); resp = opener.open(req, timeout=4); code = resp.status; resp.close(); sys.exit(0 if code == 200 else 1)"]

# Prepare librosa's numba cache in one process before the app starts (#3715).
# Run at container startup rather than during `docker build`, because numba's
# .nbc cache files are CPU-specific. Forward SIGTERM/SIGINT during preparation
# (sending SIGTERM on SIGINT too, since POSIX `&` ignores SIGINT), ignore
# preparation failures, and `exec` the app so Python stays PID 1.
CMD ["sh", "-c", "p=; trap '[ -n \"$p\" ] && kill -TERM \"$p\" 2>/dev/null; [ -n \"$p\" ] && wait \"$p\" 2>/dev/null; exit 143' TERM; trap '[ -n \"$p\" ] && kill -TERM \"$p\" 2>/dev/null; [ -n \"$p\" ] && wait \"$p\" 2>/dev/null; exit 130' INT; python tools/prepare_librosa_cache.py & p=$!; wait \"$p\" || true; trap - TERM INT; exec python app/app.py"]
