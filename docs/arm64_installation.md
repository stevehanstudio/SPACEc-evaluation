# ARM64 GPU installation for SPACEc on NVIDIA GB10

This note records a reproducible way to give an existing SPACEc 2.0.0 / Cellpose 4.3 environment CUDA access on `linux-aarch64` GB10 machines. It does not modify upstream SPACEc source.

## Why the original environment could not use the GPU

The working SPACEc environment used:

- Python 3.12
- SPACEc 2.0.0
- Cellpose 4.3
- PyTorch 2.5.1 CPU build

`torch.cuda.is_available()` was false even though `nvidia-smi` reported an NVIDIA GB10. GB10 reports compute capability 12.1 and needs a CUDA 13 PyTorch wheel. The CPU 2.5.1 wheel cannot drive that GPU.

A separate CellViT++ ARM64 environment on the same host already used:

- PyTorch `2.13.0+cu130`
- torchvision `0.28.0+cu130`
- install source: `https://download.pytorch.org/whl/cu130`
- CUDA runtime shipped by the wheel: 13.0
- driver: 580.196.07, `nvidia-smi` CUDA 13.0

That CellViT++ environment was inspected and left unchanged.

## Compatibility constraint

SPACEc 2.0.0 declares `torch<2.6`. No CUDA 13 aarch64 wheel exists for PyTorch 2.5.x. Enabling GB10 therefore requires a newer PyTorch than the published SPACEc pin. SPACEc 2.0.0 and Cellpose 4.3 were kept; only the PyTorch stack was replaced.

## Procedure

Preserve the existing environment first:

```bash
conda env export -n spacec --no-builds > spacec_env_before_gpu.yml
conda activate spacec
pip freeze > spacec_pip_freeze_before_gpu.txt
```

Install the same CUDA 13.0 build already validated on this host, without upgrading NumPy, Cellpose, or SPACEc:

```bash
printf 'numpy==1.26.4\ncellpose==4.3\nSPACEc==2.0.0\npandas<3\n' > /tmp/spacec-gpu-constraints.txt

pip install --constraint /tmp/spacec-gpu-constraints.txt \
  torch==2.13.0 torchvision==0.28.0 \
  --index-url https://download.pytorch.org/whl/cu130
```

`pip` will warn that SPACEc requires `torch<2.6`. That warning is expected on GB10.

## Verification

```bash
python - <<'PY'
import torch
from cellpose import models
import numpy as np

print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
x = torch.randn(2048, 2048, device="cuda")
print(float((x @ x).sum()))

model = models.CellposeModel(gpu=True, pretrained_model="cpsam")
print(next(model.net.parameters()).device)
PY
```

A successful check shows `2.13.0+cu130`, CUDA available, device `NVIDIA GB10`, and Cellpose-SAM parameters on `cuda:0`.

## What was not changed

- Upstream SPACEc source
- Cellpose 4.3
- SPACEc 2.0.0
- The CellViT++ conda environment
- System CUDA or the NVIDIA driver
