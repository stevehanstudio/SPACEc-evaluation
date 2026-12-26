#!/usr/bin/env python3
"""Verify CUDA compute and Cellpose-SAM GPU inference in the spacec environment."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

EVAL_ROOT = Path(__file__).resolve().parents[1]
OUT = EVAL_ROOT / "benchmarks" / "gpu_verification.json"


def synthetic_nuclei(size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(0)
    img = np.zeros((size, size), dtype=np.float32)
    yy, xx = np.ogrid[:size, :size]
    for cy, cx, radius in [(64, 64, 12), (80, 160, 10), (170, 90, 14), (180, 190, 11)]:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2] = 1.0
    img += 0.05 * rng.random(img.shape).astype(np.float32)
    return img


def main() -> None:
    import importlib.metadata as metadata
    from cellpose import models
    import spacec as sp

    report = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "spacec": metadata.version("SPACEc"),
        "cellpose": metadata.version("cellpose"),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available to PyTorch")

    report["device_name"] = torch.cuda.get_device_name(0)
    report["device_capability"] = list(torch.cuda.get_device_capability(0))
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(2048, 2048, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    report["matmul_ok"] = bool(torch.isfinite(y).all().item())
    report["matmul_peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 1024**3

    img = synthetic_nuclei()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = models.CellposeModel(gpu=True, pretrained_model="cpsam")
    device = str(next(model.net.parameters()).device)
    masks, *_ = model.eval(img, diameter=None, batch_size=8)
    torch.cuda.synchronize()
    report["cellpose_device"] = device
    report["cellpose_n_masks"] = int(np.max(masks))
    report["cellpose_runtime_s"] = time.perf_counter() - t0
    report["cellpose_peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 1024**3
    report["cellpose_peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 1024**3
    report["spacec_gpu_check"] = "called"
    sp.hf.check_for_gpu()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
