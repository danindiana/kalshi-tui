"""
device.py — GPU VRAM detection, safe CUDA/CPU selection, and optional Ollama eviction.

XGBoost booster allocation during unpickling reads CUDA_VISIBLE_DEVICES, so
pick_device() must be called BEFORE loading pickled XGBoost models.
"""

from __future__ import annotations

import os
import subprocess
import time

import requests


def pick_device(min_free_mib: int = 1500) -> str:
    """
    Return 'cuda' or 'cpu'. If no GPU has at least `min_free_mib` MiB free,
    set CUDA_VISIBLE_DEVICES="" so subsequent XGBoost imports bind to CPU.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return "cpu"

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        frees = [int(x.strip()) for x in out.strip().split("\n") if x.strip()]
    except Exception:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return "cpu"

    if not frees or max(frees) < min_free_mib:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return "cpu"
    return "cuda"


def evict_ollama(
    graceful_s: float = 15.0,
    force: bool = False,
    ollama_host: str | None = None,
) -> bool:
    """
    Ask a local Ollama server (if running) to unload resident models so VRAM
    is freed for inference/training. Returns True if eviction succeeded or no
    models were loaded.
    """
    host = (ollama_host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
    try:
        r = requests.get(f"{host}/api/ps", timeout=3)
        r.raise_for_status()
        models = r.json().get("models", [])
    except Exception:
        return True

    if not models:
        return True

    for m in models:
        name = m.get("name") or m.get("model")
        if not name:
            continue
        try:
            requests.post(
                f"{host}/api/generate",
                json={"model": name, "keep_alive": 0},
                timeout=5,
            )
        except Exception:
            pass

    deadline = time.time() + max(0.0, graceful_s)
    while time.time() < deadline:
        try:
            r = requests.get(f"{host}/api/ps", timeout=3)
            if r.ok and not r.json().get("models"):
                return True
        except Exception:
            return True
        time.sleep(1.0)

    if force:
        try:
            subprocess.run(["pkill", "-TERM", "ollama"], check=False, timeout=3)
        except Exception:
            pass
    return False
