"""Cooperative GPU slot file lock to limit concurrent Isaac Sim processes per GPU."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import subprocess
import time
from typing import Iterable

SLOTS = int(os.environ.get("ROBOMURPHY_GPU_SLOTS", "2"))
LOCKS = Path(os.environ.get("ROBOMURPHY_GPU_LOCK_DIR", "/tmp/robomurphy-gpu-slots")).expanduser()
WAIT_S = 0.2
_held = []


def detect_gpus() -> list[int]:
    """Detect available GPU indices from CUDA_VISIBLE_DEVICES or nvidia-smi (falls back to [0])."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        out: list[int] = []
        for tok in cvd.split(","):
            tok = tok.strip()
            if tok.isdigit():
                out.append(int(tok))
        if out:
            return out
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        idxs = [int(line.strip()) for line in res.stdout.splitlines() if line.strip().isdigit()]
        if idxs:
            return idxs
    except Exception:
        pass
    return [0]


def _try_acquire(gpu: int) -> int | None:
    LOCKS.mkdir(parents=True, exist_ok=True)
    for slot in range(max(1, SLOTS)):
        stream = open(LOCKS / f"gpu{gpu}-{slot}.lock", "a")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            continue
        stream.truncate(0)
        stream.write(f"{os.getpid()} robomurphy\n")
        stream.flush()
        _held.append(stream)
        print(f"[gpu_slot] holding gpu {gpu} slot {slot} (pid={os.getpid()}, locks={LOCKS})", flush=True)
        return slot
    return None


def hold(gpu: int) -> int:
    """Acquire one Isaac Sim slot on ``gpu`` for this process lifetime."""
    waiting = False
    while True:
        slot = _try_acquire(gpu)
        if slot is not None:
            return slot
        if not waiting:
            print(f"[gpu_slot] gpu {gpu}: all {SLOTS} slots taken, waiting...", flush=True)
            waiting = True
        time.sleep(WAIT_S)


def hold_any(gpus: Iterable[int] | None = None) -> int:
    """Acquire the first free Isaac Sim slot across ``gpus`` and set CUDA_VISIBLE_DEVICES before SimulationApp starts."""
    gpu_list = list(gpus) if gpus is not None else detect_gpus()
    if not gpu_list:
        gpu_list = [0]
    waiting = False
    while True:
        for g in gpu_list:
            slot = _try_acquire(g)
            if slot is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
                os.environ["ROBOMURPHY_GPU_ID"] = str(g)
                return g
        if not waiting:
            print(f"[gpu_slot] all slots busy across gpus {gpu_list}, waiting...", flush=True)
            waiting = True
        time.sleep(WAIT_S)
