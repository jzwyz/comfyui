FROM python:3.13-slim-trixie

ARG MALTRAINER_COMMIT=7477f0ff5d59bdfcd3bd531920321824841e6408
ARG TRAINER_UID=1000
ARG TRAINER_GID=1000

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git libgl1 libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch torchvision

RUN git clone https://github.com/malcolmamal/maltrainer.git /opt/maltrainer \
    && git -C /opt/maltrainer checkout "$MALTRAINER_COMMIT" \
    && python -m pip install -r /opt/maltrainer/requirements.lock

RUN groupadd -o -g "$TRAINER_GID" trainer \
    && useradd -m -u "$TRAINER_UID" -g trainer trainer \
    && install -d -o trainer -g trainer /opt/qwen-trainer /workspace/training

COPY --chown=trainer:trainer qwen_runner.py /opt/qwen-trainer/qwen_runner.py

USER trainer
WORKDIR /workspace
ENTRYPOINT ["python", "/opt/qwen-trainer/qwen_runner.py"]
