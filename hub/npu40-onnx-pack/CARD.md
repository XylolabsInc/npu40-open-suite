---
library_name: kernels
license: other
license_name: xylolabs-proprietary-1.0
license_link: https://github.com/XylolabsInc/npu40-open-suite/blob/main/LICENSE
tags:
- kernels
- vendor
- npu40
- pciecard
- npu
---

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/kernels/Xylolabs/onnx-pack-NPU40/resolve/main/assets/xylolabs-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://huggingface.co/kernels/Xylolabs/onnx-pack-NPU40/resolve/main/assets/xylolabs-lockup.svg">
    <img class="mx-auto" alt="Xylolabs" src="https://huggingface.co/kernels/Xylolabs/onnx-pack-NPU40/resolve/main/assets/xylolabs-lockup.svg" width="256" height="40">
  </picture>
  <h1>onnx-pack-NPU40</h1>
</div>

Compile a multi-input ONNX graph into an N40 pack for PCIe NPU card. [npu40-open-compiler](https://github.com/XylolabsInc/npu40-open-compiler) lowers supported dense layers to N40 and stores the other supported operators in a host graph plan.

## Usage

```python
import torch
from kernels import get_kernel

repo = "Xylolabs/onnx-pack-NPU40"
op = get_kernel(repo, version=1, backend="cpu", trust_remote_code=[repo])
pack = op.compile_onnx_pack("model.onnx", bits=8, mode="global8")
metadata = op.validate_pack(pack)
outputs = op.run(pack, [torch.randn(1, 64), torch.randn(1, 64)], backend="cpu-sim")
```

The example assumes two float32 inputs of shape `[1, 64]`. Pass input tensors in ONNX graph order. `inspect` reads the archive manifest and `validate_pack` verifies its sizes and content digests. Dense Conv2d and Gemm use the accelerator path in device mode.

Install `torch` and `numpy` alongside `kernels`. Put `n40c` and `npu40-rt` on `PATH` or set `N40C_BIN` and `NPU40_RT_BIN`. Use `backend="device"` on a Linux host with `/dev/npu40_0`.

## License

Xylolabs Proprietary License 1.0. See `LICENSE.txt` and `NOTICE.txt` in the build.

