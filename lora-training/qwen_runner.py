"""Run inside the Qwen Image 2.1 LoRA trainer container. See docs/qwen-image-lora-runner.md."""

import argparse
import fcntl
import hashlib
import io
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx

GIB = 1024**3
WEIGHTS = {
    "transformer_path": "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
    "text_encoder_path": "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "vae_path": "vae/qwen_image_2.1_vae_bf16.safetensors",
}
ENTRY = "train_qwen_image_2_1_lora.py"
logger = logging.getLogger("qwen_runner")


class EngineBusy(RuntimeError):
    pass


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def available_memory():
    return (
        int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
        * 1024
    )


def touch_health(root):
    (root / "runner.heartbeat").write_text(str(time.time()), encoding="utf-8")


def preflight(args):
    if not (args.trainer / ENTRY).is_file():
        raise RuntimeError("缺少 maltrainer 入口")
    if not (args.trainer / "templates/qwen_image_2_1_template.yaml").is_file():
        raise RuntimeError("缺少 Qwen Image 2.1 训练模板")
    for filename in WEIGHTS.values():
        if not (args.models / filename).is_file():
            raise RuntimeError("缺少模型 " + filename)
    if not (args.models / "loras").is_dir():
        raise RuntimeError("缺少 ComfyUI loras 目录")


def gpu_info():
    # Keep CUDA context in the probe child, not the long-lived runner.
    code = """import torch,json
x=torch.ones((32,32),device="cuda",dtype=torch.bfloat16,requires_grad=True)
(x@x).sum().backward()
assert x.grad.isfinite().all() and x.grad.abs().sum()>0
print(json.dumps([torch.cuda.get_device_name(), torch.cuda.mem_get_info()[0], torch.__version__]))"""
    return json.loads(subprocess.check_output([sys.executable, "-c", code], timeout=60))


def configuration(args, folder, job):
    import yaml

    config = yaml.safe_load(
        (args.trainer / "templates/qwen_image_2_1_template.yaml").read_text()
    )
    p = job["params"]
    config["model"].update({k: str(args.models / v) for k, v in WEIGHTS.items()})
    config["dataset"].update(
        path=str(folder / "images"),
        resolution=512,
        num_workers=0,
        trigger=job["trigger"],
    )
    config["lora"].update(rank=p["rank"], alpha=p["rank"])
    config["train"].update(batch_size=1, max_steps=p["steps"], save_every=p["interval"])
    config["output"].update(
        path=str(folder / "out"), name="photo", format="diffusers", embed_config=False
    )
    (folder / "train.yaml").write_text(yaml.safe_dump(config, allow_unicode=True))


def export(folder, models, job):
    from safetensors import safe_open

    dest = models / "loras" / "shmily" / job["id"]
    dest.mkdir(parents=True, exist_ok=True)
    # Some trainer versions write both the last periodic checkpoint and a final copy.
    checkpoints = {}
    final_step = job["params"]["steps"]
    for path in sorted((folder / "out").glob("*.safetensors")):
        match = re.search(r"step[_-]?(\d+)", path.stem)
        step = int(match[1]) if match else final_step
        if not 0 < step <= final_step:
            raise RuntimeError("训练器输出的保存步数超出范围")
        if not match or step not in checkpoints:
            checkpoints[step] = path
    if final_step not in checkpoints or len(checkpoints) > 20:
        raise RuntimeError("缺少最终权重或候选数量超限")
    result = []
    for step, path in sorted(checkpoints.items()):
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            keys = list(weights.keys())
            changed = False
            for key in keys:
                if not key.startswith("diffusion_model."):
                    raise RuntimeError("无法识别的权重前缀")
                tensor = weights.get_tensor(key)
                if not tensor.isfinite().all():
                    raise RuntimeError("权重含非有限值")
                if "lora_B" in key and tensor.count_nonzero().item():
                    changed = True
            if not changed or not any("lora_A" in key for key in keys):
                raise RuntimeError("LoRA 参数未更新")
        sha = digest(path)
        tmp = dest / (sha + ".part")
        shutil.copyfile(path, tmp)
        if digest(tmp) != sha:
            raise RuntimeError("权重校验失败")
        tmp.replace(dest / (sha + ".safetensors"))
        result.append({"step": step, "digest": sha})
    return result


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


class Reporter:
    def __init__(self, post, job_id, attempt=1, log_seq=0, health_root=None):
        self.post = post
        self.job_id = job_id
        self.attempt = attempt
        self.health_root = health_root
        self.metrics = {}
        self.seq = log_seq
        self.pending = []

    def log(self, text):
        text = str(text)
        while text:
            chunk, text = text[:16384], text[16384:]
            self.seq += 1
            self.pending.append({"seq": self.seq, "text": chunk})
            if len(self.pending) > 20:
                self.pending = self.pending[-20:]

    def report(
        self,
        status,
        *,
        step=0,
        error="",
        wait_reason="",
        checkpoints=None,
        metrics=None,
    ):
        payload = {
            "status": status,
            "attempt": self.attempt,
            "step": step,
            "error": error[:300],
            "wait_reason": wait_reason[:200],
            "metrics": metrics if metrics is not None else self.metrics,
            "checkpoints": checkpoints or [],
            "logs": self.pending[:20],
        }
        sent = len(payload["logs"])
        result = self.post(payload)
        if self.health_root is not None:
            touch_health(self.health_root)
        self.pending = self.pending[sent:]
        current = result.get("status") if isinstance(result, dict) else result
        if current in ("cancel_requested", "cancelled"):
            raise InterruptedError
        return current


def post_json(client, path, payload=None):
    last = None
    for attempt in range(3):
        try:
            response = client.post(path, json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as exc:
            last = exc
            if attempt < 2:
                time.sleep(2)
    raise last


def queue_empty(engine):
    data = engine.get("/queue").raise_for_status().json()
    return not data.get("queue_running") and not data.get("queue_pending")


def read_new_log(path, offset):
    if not path.exists():
        return "", offset
    with path.open("rb") as source:
        source.seek(offset)
        data = source.read()
        return data.decode("utf-8", "replace"), source.tell()


def latest_step(path, total):
    if not path.exists():
        return 0
    with path.open("rb") as source:
        size = source.seek(0, 2)
        source.seek(max(0, size - 8192))
        data = source.read()
    matches = re.findall(rb"(\d+)\s*/\s*" + str(total).encode() + rb"\b", data)
    return int(matches[-1]) if matches else 0


def wait_for_idle(engine, reporter, idle_seconds):
    idle_since = None
    reporter.log(f"等待 ComfyUI 队列连续空闲 {idle_seconds} 秒\n")
    while True:
        try:
            empty = queue_empty(engine)
        except httpx.HTTPError:
            idle_since = None
            reporter.log("ComfyUI 暂时不可用，继续等待\n")
            reporter.report("waiting_idle", wait_reason="ComfyUI 暂时不可用")
            time.sleep(5)
            continue
        if empty:
            if idle_since is None:
                idle_since = time.monotonic()
                reporter.log("ComfyUI 队列为空，开始连续空闲计时\n")
            elapsed = int(time.monotonic() - idle_since)
            if elapsed >= idle_seconds:
                reporter.log(f"ComfyUI 已连续空闲 {elapsed} 秒，准备训练\n")
                return
            reason = (
                f"等待 ComfyUI 连续空闲 {min(elapsed, idle_seconds)}/{idle_seconds} 秒"
            )
        else:
            if idle_since is not None:
                reporter.log("ComfyUI 出现新任务，重新等待空闲\n")
            idle_since = None
            reason = "等待 ComfyUI 队列空闲"
        reporter.report("waiting_idle", wait_reason=reason)
        time.sleep(5)


def execute(args, job, lock, reporter, fetch, attempt):
    folder = args.root / job["id"] / f"attempt-{attempt}"
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=True)
    metrics = {}
    reporter.metrics = metrics
    for index, item in enumerate(job["images"]):
        data = fetch(item)
        expected = item.get("digest")
        if expected and hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError("训练图片摘要校验失败")
        (images / f"{index}.png").write_bytes(data)
        caption = " ".join(item["caption"].split())
        trigger = job["trigger"]
        caption = re.sub(
            rf"(?<!\w){re.escape(trigger)}(?!\w)", "", caption, flags=re.I
        ).strip(" ,")
        (images / f"{index}.txt").write_text(f"{trigger}, {caption}", encoding="utf-8")
        if index % 5 == 0:
            reporter.report("preparing", metrics=metrics)
    reporter.log(f"已准备 {len(job['images'])} 张训练图片\n")
    with httpx.Client(base_url=args.comfy, timeout=20) as engine:
        if not queue_empty(engine):
            raise EngineBusy
        engine.post(
            "/free", json={"unload_models": True, "free_memory": True}
        ).raise_for_status()
        if not queue_empty(engine):
            raise EngineBusy
        for _ in range(10):
            time.sleep(3)
            gpu, free, torch_version = gpu_info()
            if free >= args.min_vram * GIB and available_memory() >= args.min_ram * GIB:
                break
            reporter.report("preparing", metrics=metrics)
        else:
            raise RuntimeError(
                "可用内存或显存低于训练机配置，请检查 Windows、WSL 和 ComfyUI"
            )
        metrics.update(
            gpu=gpu,
            torch=torch_version,
            free_vram_gb=round(free / GIB, 2),
            free_ram_gb=round(available_memory() / GIB, 2),
        )
    git = subprocess.run(
        ["git", "-C", str(args.trainer), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    metrics["trainer"] = git.stdout.strip() or digest(args.trainer / ENTRY)
    metrics["base_sha256"] = digest(args.models / WEIGHTS["transformer_path"])
    p = job["params"]
    minimum = (
        2 * GIB + ((p["steps"] + p["interval"] - 1) // p["interval"]) * 256 * 1024**2
    )
    if (
        min(shutil.disk_usage(folder).free, shutil.disk_usage(args.models).free)
        < 2 * minimum
    ):
        raise RuntimeError("候选权重磁盘空间不足")
    configuration(args, folder, job)
    log_path = folder / "train.log"
    start = time.monotonic()
    reporter.log(f"开始第 {attempt} 次训练：{p['steps']} 步，rank {p['rank']}\n")
    reporter.report("training", step=0, metrics=metrics)
    offset = 0
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, ENTRY, "--config", str(folder / "train.yaml")],
            cwd=args.trainer,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=(lock.fileno(),),
            env={
                k: v
                for k, v in os.environ.items()
                if k != "SHMILY_TRAINING_RUNNER_TOKEN"
            },
        )
        try:
            while process.poll() is None:
                time.sleep(4)
                text, offset = read_new_log(log_path, offset)
                if text:
                    reporter.log(text)
                step = latest_step(log_path, p["steps"])
                metrics["seconds"] = round(time.monotonic() - start)
                metrics["min_free_ram_gb"] = min(
                    metrics.get("min_free_ram_gb", 99),
                    round(available_memory() / GIB, 2),
                )
                reporter.report("training", step=step, metrics=metrics)
        finally:
            stop(process)
    text, offset = read_new_log(log_path, offset)
    if text:
        reporter.log(text)
    if process.returncode:
        raise RuntimeError(f"训练进程返回 {process.returncode}，请查看容器日志")
    reporter.log("训练完成，开始校验并导出 LoRA\n")
    reporter.report("exporting", step=p["steps"], metrics=metrics)
    result = export(folder, args.models, job)
    reporter.log(f"LoRA 导出完成，共 {len(result)} 个候选权重\n")
    return dict(
        status="succeeded",
        attempt=attempt,
        step=p["steps"],
        checkpoints=result,
        metrics=metrics,
    )


def run(args, lock):
    state = args.root / "runner.id"
    if not state.exists():
        state.write_text(str(uuid.uuid4()), encoding="utf-8")
    runner = str(uuid.UUID(state.read_text().strip()))
    token = os.environ["SHMILY_TRAINING_RUNNER_TOKEN"]
    while True:
        try:
            with httpx.Client(
                base_url=args.photo.rstrip("/") + "/api/v1/training/runner/",
                headers={"Authorization": "Bearer " + token},
                timeout=60,
            ) as photo:
                while True:
                    job = post_json(photo, "claim/" + runner)
                    touch_health(args.root)
                    if not job:
                        time.sleep(5)
                        continue
                    key = str(uuid.UUID(job.get("recover") or job["id"]))
                    endpoint = runner + "/" + key
                    record = args.root / (key + ".json")
                    if job.get("recover") and record.exists():
                        post_json(photo, endpoint, json.loads(record.read_text()))
                        continue
                    max_attempts = max(
                        1, int(job.get("max_attempts") or args.max_attempts)
                    )
                    status = job.get("status", "waiting_idle")
                    attempts = int(job.get("attempts") or 0)
                    if job.get("recover") and status in (
                        "preparing",
                        "training",
                        "exporting",
                    ):
                        attempt = attempts + 1
                        if attempt > max_attempts:
                            outcome = {
                                "status": "failed",
                                "attempt": max_attempts,
                                "error": "训练容器重启导致训练中断，重试次数已用尽",
                            }
                            record.write_text(json.dumps(outcome))
                            post_json(photo, endpoint, outcome)
                            continue
                        reporter = Reporter(
                            lambda payload: post_json(photo, endpoint, payload),
                            key,
                            attempt,
                            int(job.get("log_seq") or 0),
                            args.root,
                        )
                        reporter.log("检测到上次训练未完成，释放资源并准备自动重试\n")
                        reporter.report(
                            "waiting_idle", wait_reason="上次训练中断，准备重试"
                        )
                    else:
                        attempt = max(1, attempts) if job.get("recover") else 1
                        reporter = Reporter(
                            lambda payload: post_json(photo, endpoint, payload),
                            key,
                            attempt,
                            int(job.get("log_seq") or 0),
                            args.root,
                        )
                        if job.get("recover"):
                            reporter.log("训练容器恢复等待中的任务\n")
                    idle_ready = False
                    idle_seconds = job.get("idle_seconds")
                    if idle_seconds is None:
                        idle_seconds = 120
                    with httpx.Client(base_url=args.comfy, timeout=20) as engine:
                        with httpx.Client(follow_redirects=True, timeout=120) as direct:

                            def fetch(item):
                                if item.get("url"):
                                    response = direct.get(item["url"])
                                else:
                                    response = photo.get(
                                        endpoint + "/images/" + item["id"]
                                    )
                                response.raise_for_status()
                                return response.content

                            while True:
                                try:
                                    if not idle_ready:
                                        wait_for_idle(
                                            engine,
                                            reporter,
                                            float(idle_seconds),
                                        )
                                        idle_ready = True
                                    prepared = post_json(
                                        photo,
                                        endpoint + "/prepare",
                                        {"attempt": attempt},
                                    )
                                except InterruptedError:
                                    outcome = {
                                        "status": "cancelled",
                                        "attempt": attempt,
                                    }
                                    record.write_text(json.dumps(outcome))
                                    try:
                                        post_json(photo, endpoint, outcome)
                                    except httpx.HTTPError:
                                        pass
                                    break
                                state = prepared.get("status")
                                if state == "waiting_idle":
                                    reason = prepared.get("reason") or "等待空闲"
                                    reporter.report("waiting_idle", wait_reason=reason)
                                    time.sleep(5)
                                    try:
                                        if not queue_empty(engine):
                                            idle_ready = False
                                    except httpx.HTTPError:
                                        idle_ready = False
                                    continue
                                if state in ("cancel_requested", "cancelled"):
                                    outcome = {
                                        "status": "cancelled",
                                        "attempt": attempt,
                                    }
                                    record.write_text(json.dumps(outcome))
                                    break
                                if state == "failed":
                                    outcome = {
                                        "status": "failed",
                                        "attempt": attempt,
                                        "error": prepared.get("error")
                                        or "训练素材准备失败",
                                    }
                                    record.write_text(json.dumps(outcome))
                                    post_json(photo, endpoint, outcome)
                                    break
                                if state != "preparing":
                                    raise RuntimeError(f"准备接口返回异常状态: {state}")
                                try:
                                    if not queue_empty(engine):
                                        reporter.report(
                                            "waiting_idle",
                                            wait_reason="ComfyUI 出现新任务，重新等待",
                                        )
                                        idle_ready = False
                                        continue
                                except httpx.HTTPError:
                                    reporter.report(
                                        "waiting_idle",
                                        wait_reason="ComfyUI 暂时不可用，重新等待",
                                    )
                                    idle_ready = False
                                    continue
                                job = {**job, **prepared}
                                try:
                                    outcome = execute(
                                        args, job, lock, reporter, fetch, attempt
                                    )
                                except EngineBusy:
                                    reporter.log(
                                        "启动前 ComfyUI 出现新任务，退回等待\n"
                                    )
                                    reporter.report(
                                        "waiting_idle",
                                        wait_reason="ComfyUI 出现新任务，重新等待",
                                    )
                                    idle_ready = False
                                    continue
                                except InterruptedError:
                                    outcome = {
                                        "status": "cancelled",
                                        "attempt": attempt,
                                    }
                                    record.write_text(json.dumps(outcome))
                                    try:
                                        post_json(photo, endpoint, outcome)
                                    except httpx.HTTPError:
                                        pass
                                    break
                                except Exception as exc:
                                    message = (
                                        str(exc)[:280]
                                        if isinstance(exc, (RuntimeError, ValueError))
                                        else "训练服务异常，请检查容器日志"
                                    )
                                    reporter.log(
                                        f"第 {attempt} 次训练失败：{message}\n"
                                    )
                                    if attempt < max_attempts:
                                        previous = attempt
                                        attempt += 1
                                        reporter.attempt = attempt
                                        try:
                                            reporter.report(
                                                "waiting_idle",
                                                wait_reason=(
                                                    f"第 {previous} 次失败，自动重试"
                                                    f"（{attempt}/{max_attempts}）"
                                                ),
                                            )
                                        except InterruptedError:
                                            outcome = {
                                                "status": "cancelled",
                                                "attempt": attempt,
                                            }
                                            record.write_text(json.dumps(outcome))
                                            break
                                        idle_ready = False
                                        time.sleep(3)
                                        continue
                                    outcome = {
                                        "status": "failed",
                                        "attempt": attempt,
                                        "error": message,
                                        "metrics": reporter.metrics,
                                    }
                                    record.write_text(json.dumps(outcome))
                                    try:
                                        reporter.report(
                                            "failed",
                                            error=message,
                                            metrics=reporter.metrics,
                                        )
                                    except InterruptedError:
                                        outcome = {
                                            "status": "cancelled",
                                            "attempt": attempt,
                                        }
                                        record.write_text(json.dumps(outcome))
                                    break
                                else:
                                    record.write_text(json.dumps(outcome))
                                    reporter.report(
                                        "succeeded",
                                        step=outcome["step"],
                                        checkpoints=outcome["checkpoints"],
                                        metrics=outcome["metrics"],
                                    )
                                    break
                            if outcome.get("status") == "cancelled":
                                try:
                                    post_json(photo, endpoint, outcome)
                                except httpx.HTTPError:
                                    pass
        except httpx.HTTPError as exc:
            logger.error("Photo 连接失败: %s", exc)
            time.sleep(10)
        except Exception as exc:
            logger.error("训练服务异常: %s", exc)
            time.sleep(10)


def smoke(args, lock):
    """Local 20-step verification, without Photo or an external training dataset."""
    from PIL import Image, ImageOps

    if not args.trigger or not re.fullmatch(
        r"[a-zA-Z][a-zA-Z0-9_]{1,63}", args.trigger
    ):
        raise ValueError("--smoke 需要指定英文触发词 --trigger")
    sources = {}
    images = []
    for file in sorted(args.smoke.iterdir()):
        if file.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        caption = file.with_suffix(".txt").read_text(encoding="utf8").strip()
        if not caption:
            raise ValueError("存在空标注")
        key = str(uuid.uuid4())
        sources[key] = file
        images.append({"id": key, "caption": caption, "url": None, "digest": None})
    if not images:
        raise ValueError("没有可用的训练图片")

    def fetch(item):
        with Image.open(sources[item["id"]]) as source:
            pic = ImageOps.exif_transpose(source).convert("RGBA")
            pic = ImageOps.fit(pic, (512, 512), Image.Resampling.LANCZOS)
            pic.info.clear()
            output = io.BytesIO()
            pic.save(output, "PNG")
            return output.getvalue()

    def report(payload):
        logger.info(
            "%s step=%s error=%s",
            payload.get("status"),
            payload.get("step"),
            payload.get("error", ""),
        )
        return payload["status"]

    job_id = str(uuid.uuid4())
    reporter = Reporter(report, job_id, 1, 0)
    job = {
        "id": job_id,
        "images": images,
        "trigger": args.trigger,
        "params": {"steps": 20, "interval": 20, "rank": 16},
    }
    logger.info("试跑任务 %s", job["id"])
    try:
        with httpx.Client(base_url=args.comfy, timeout=20) as engine:
            wait_for_idle(engine, reporter, 0)
        result = execute(args, job, lock, reporter, fetch, 1)
        (args.root / job["id"] / "result.json").write_text(json.dumps(result))
        logger.info("ComfyUI 测试目录 %s", args.models / "loras" / "shmily" / job["id"])
    finally:
        folder = args.root / job["id"] / "attempt-1" / "images"
        if folder.is_dir():
            shutil.rmtree(folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.home() / "shmily-training")
    parser.add_argument("--photo")
    parser.add_argument("--comfy", default="http://127.0.0.1:8188")
    parser.add_argument("--min-vram", type=float, default=12)
    parser.add_argument("--min-ram", type=float, default=16)
    parser.add_argument("--max-attempts", type=int, default=3)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--doctor", action="store_true")
    modes.add_argument("--smoke", type=Path)
    parser.add_argument("--trigger")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    os.umask(0o077)
    args.root = args.root.resolve()
    args.trainer = args.trainer.resolve()
    args.models = args.models.resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    preflight(args)
    with (args.root / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.doctor:
            logger.info(
                "GPU、可用显存字节、PyTorch=%s，WSL 可用内存 GiB=%.2f",
                gpu_info(),
                available_memory() / GIB,
            )
            return
        if args.smoke:
            smoke(args, lock)
            return
        if not args.photo:
            parser.error("请指定 --photo")
        run(args, lock)


if __name__ == "__main__":
    main()
