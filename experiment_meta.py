"""Capture experiment metadata at run start.

Writes a meta.json next to checkpoints/results so that six months later
you can still answer 'what config produced this number?'.
"""
from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone

import torch

from config import Config


def _git_sha() -> str | None:
    """Current git commit SHA, with -dirty suffix if working tree has changes."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.call(
            ["git", "diff", "--quiet"],
            stderr=subprocess.DEVNULL,
        ) != 0
        return f"{sha}{'-dirty' if dirty else ''}"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def save_run_metadata(cfg: Config, run_dir: str, extra: dict | None = None) -> str:
    """Write meta.json into run_dir capturing full reproducibility info."""
    os.makedirs(run_dir, exist_ok=True)
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": cfg.logging.run_id,
        "git_sha": _git_sha(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "config": asdict(cfg),
    }
    if extra:
        meta["extra"] = extra

    path = os.path.join(run_dir, "meta.json")
    with open(path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return path