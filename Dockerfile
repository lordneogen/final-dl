# Experiment environment for the RTX 3090 (24 GB, Ampere).
# The image carries the environment only; the repository, the data and the results are bind-mounted
# at /workspace, so `docker compose up` reads the project you copied and writes results back into it.
#
# The base image already contains a validated torch + CUDA 12.4 + cuDNN combination, which avoids
# resolving the CUDA/toolchain matrix on the machine that has the only GPU.
ARG BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
FROM ${BASE_IMAGE}

ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/workspace/.cache/huggingface \
    HUGGINGFACE_HUB_CACHE=/workspace/.cache/huggingface/hub \
    XDG_CACHE_HOME=/workspace/.cache \
    TOKENIZERS_PARALLELISM=false \
    TRANSFORMERS_VERBOSITY=warning

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates fonts-dejavu-core git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt requirements.txt
RUN python -m pip install -r requirements.txt

RUN mkdir -p /workspace/.cache /workspace/logs

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

# Numeric ids: docker-compose.yml passes the host uid/gid through, and the base image already owns
# uid 1000 for its own user, so no passwd entry is created here.
USER ${APP_UID}:${APP_GID}

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python", "-m", "scripts.run_all"]
