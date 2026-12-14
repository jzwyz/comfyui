import os
import signal
import subprocess
import sys
import time
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from pathlib import Path


def healthy():
    try:
        with closing(HTTPConnection("127.0.0.1", 8188, timeout=3)) as conn:
            conn.request("GET", "/")
            return conn.getresponse().status == 200
    except (OSError, HTTPException):
        return False


def run(args):
    venv = Path(os.environ["VIRTUAL_ENV"])
    python = venv / "bin/python"
    if not python.exists():
        subprocess.run(["uv", "venv", "--allow-existing", "--system-site-packages", "--python", sys.executable, venv], check=True)

    start_deadline = time.monotonic() + 120
    failures = 0
    with subprocess.Popen([python, "main.py", *args]) as server:
        signal.signal(signal.SIGINT, lambda *_: server.send_signal(signal.SIGINT))
        signal.signal(signal.SIGTERM, lambda *_: server.send_signal(signal.SIGINT))
        while True:
            try:
                return server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass

            if healthy():
                start_deadline = 0
                failures = 0
            elif time.monotonic() >= start_deadline:
                failures += 1
                if failures == 3:
                    print("ComfyUI failed three health checks. Restarting the container.", flush=True)
                    server.send_signal(signal.SIGINT)
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()
                    return 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--healthcheck"]:
        sys.exit(0 if healthy() else 1)
    sys.exit(run(sys.argv[1:]))
