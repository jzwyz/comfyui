FROM python:3.14-slim-trixie

RUN set -eux; \
    sed -i 's|deb.debian.org/debian|mirrors.cloud.tencent.com/debian|g; s|security.debian.org/debian-security|mirrors.cloud.tencent.com/debian-security|g' /etc/apt/sources.list.d/debian.sources; \
    apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates ffmpeg git libgl1 libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/*; \
    python -m pip install --no-cache-dir --index-url https://mirrors.cloud.tencent.com/pypi/simple \
    uv==0.13.14; \
    rm -rf /root/.cache/pip

WORKDIR /workspace/comfyui
ENV UV_LINK_MODE=copy PYTHONUNBUFFERED=1 UV_DEFAULT_INDEX=https://mirrors.cloud.tencent.com/pypi/simple

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --default-index https://mirrors.cloud.tencent.com/pytorch-wheels/whl/cu130 torch torchvision torchaudio
COPY requirements.txt manager_requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r requirements.txt -r manager_requirements.txt

ARG COMFYUI_UID=1000
ARG COMFYUI_GID=1000
RUN groupadd -o -g "$COMFYUI_GID" comfy \
    && useradd -m -u "$COMFYUI_UID" -g comfy comfy

COPY --chown=comfy:comfy . .
RUN install -d -o comfy -g comfy models input output user custom_nodes previews temp

ENV VIRTUAL_ENV=/home/comfy/.venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
USER comfy
EXPOSE 8188
ENTRYPOINT ["python", "docker/entrypoint.py"]
CMD ["--listen", "0.0.0.0", "--temp-directory", "/tmp/comfyui", "--enable-manager", "--enable-assets"]
