"""ROCm environment helpers.

These utilities are deliberately defensive: the same code path must run on
CUDA, ROCm, and CPU backends for CI sanity checking.
"""
from __future__ import annotations

import os
import platform
from dataclasses import dataclass, asdict
from typing import Dict, Optional

import torch


def hip_available() -> bool:
    """True if PyTorch was built against HIP (ROCm)."""
    return getattr(torch.version, "hip", None) is not None


@dataclass
class ROCmEnvironment:
    torch_version: str
    hip_version: Optional[str]
    cuda_available: bool
    device_count: int
    devices: list
    rocm_path: Optional[str]
    hsa_override_gfx_version: Optional[str]


def describe_rocm_env() -> Dict:
    devices = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            devices.append(
                {
                    "index": i,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / 1e9, 1),
                }
            )

    env = ROCmEnvironment(
        torch_version=torch.__version__,
        hip_version=getattr(torch.version, "hip", None),
        cuda_available=torch.cuda.is_available(),
        device_count=torch.cuda.device_count() if torch.cuda.is_available() else 0,
        devices=devices,
        rocm_path=os.environ.get("ROCM_PATH"),
        hsa_override_gfx_version=os.environ.get("HSA_OVERRIDE_GFX_VERSION"),
    )
    return asdict(env)


if __name__ == "__main__":
    import json
    print(json.dumps(describe_rocm_env(), indent=2))
    print("platform:", platform.platform())
