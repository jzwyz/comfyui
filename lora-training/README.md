# Qwen Image 2.1 LoRA trainer container

This service is launched alongside `comfyui` by [`../compose.yaml`](../compose.yaml).
It polls Shmily Photo for training jobs, downloads private training snapshots through
short-lived COS URLs, waits for ComfyUI to stay idle, runs the pinned
[`maltrainer`](https://github.com/malcolmamal/maltrainer) Qwen Image 2.1 trainer,
and writes validated LoRA artifacts into the shared ComfyUI models volume:

```text
/workspace/comfyui/models/loras/shmily/<job_id>/<sha256>.safetensors
```

Docker Compose variables used by the service:

| Variable | Purpose |
| --- | --- |
| `SHMILY_PHOTO_URL` | Photo origin including deployment prefix, without `/api/v1`, for example `https://photo.example.com/aigc` |
| `SHMILY_TRAINING_RUNNER_TOKEN` | Shared runner credential configured in Photo |
| `COMFYUI_MODELS_DIR` | Host path of ComfyUI's `models` directory, mounted into both containers |
| `QWEN_TRAINING_WORK_DIR` | Persistent host path for `runner.id`, logs, configs and per-attempt outputs |
| `SHMILY_TRAINING_MAX_ATTEMPTS` | Fallback maximum attempts, default `3` |
| `MALTRAINER_COMMIT` | Pinned maltrainer commit, default `7477f0ff5d59bdfcd3bd531920321824841e6408` |

The runner checks ComfyUI `/queue` before claiming GPU time and waits for the
configured continuous idle period. Photo pauses new generation batches while a
job is in `preparing`, `training` or `exporting`. Heartbeats, logs and retry
state are reported back to Photo; the service never exposes an inbound port.
