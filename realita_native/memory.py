"""Check board-wide memory on Windows, where CUDA can overstate free VRAM."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import torch


def device_memory(device):
    free, total = torch.cuda.mem_get_info(device)
    if sys.platform != "win32":
        return free, total
    try:
        uuid = str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
        tool = Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe"
        result = subprocess.run(
            [str(tool), "--id=GPU-" + uuid, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, timeout=3, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        physical = int(result.stdout.strip()) * 2**20
        if 0 <= physical <= total:
            free = min(physical, free)
    except (OSError, ValueError, KeyError, AttributeError, subprocess.SubprocessError):
        pass
    return free, total


def auto_budget(requested, available, total):
    if requested != -1:
        return requested
    # Leave room for transient conversion buffers, KV history and both decoders
    # when Windows is sharing a board with other applications.
    if sys.platform == "win32" and available < 18 * 2**30 and total - available >= 3 * 2**30:
        return 0
    return requested
