# Python 3.12 and CUDA 12.8. PyTorch 2.11 and 2.12 refuse the setuptools of requirements.txt.
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime

WORKDIR /alexandria

# Install system dependencies for audio processing
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsndfile1 && \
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
     alexandria_run_manifest.py alexandria_zip_publication.py app_venv.py epub_html5.py gpu_stats.py llm_enricher.py \
     /alexandria/
COPY tools/voice_lab/ /alexandria/tools/voice_lab/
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

CMD ["python", "app/app.py"]
