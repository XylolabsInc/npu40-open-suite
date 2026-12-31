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
    <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/kernels/Xylolabs/fused-mlp-NPU40/resolve/main/assets/xylolabs-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://huggingface.co/kernels/Xylolabs/fused-mlp-NPU40/resolve/main/assets/xylolabs-lockup.svg">
    <img class="mx-auto" alt="Xylolabs" src="https://huggingface.co/kernels/Xylolabs/fused-mlp-NPU40/resolve/main/assets/xylolabs-lockup.svg" width="256" height="40">
  </picture>
  <h1>fused-mlp-NPU40</h1>
</div>

Compile an MLP, SwiGLU, or convolution block to PCIe NPU card N40. This package builds the ONNX operators in Python and calls [npu40-open-compiler](https://github.com/XylolabsInc/npu40-open-compiler) for fusion and lowering.

## Usage

```python
import torch
from kernels import get_kernel

repo = "Xylolabs/fused-mlp-NPU40"
op = get_kernel(repo, version=1, backend="cpu", trust_remote_code=[repo])
block = op.prepare_mlp(
    torch.randn(128, 64) * 0.1,
    torch.randn(64, 128) * 0.1,
    calib=torch.randn(16, 64),
)
y = op.mlp(torch.randn(1, 64), block, backend="sim")
```

`prepare_mlp` accepts a pair of linear weights and optional biases. Use `prepare_swiglu` for gate, up, and down weights or `prepare_conv_bn_act` for convolution, batch normalization, and activation. All three return a compiled block that can be passed to `mlp`, `validate`, or `reference`.

Install `torch` and `numpy` alongside `kernels`. Put `n40c` on `PATH` or set `N40C_BIN`.

The compiled files are for the simulator. To run a layer on an PCIe NPU card, export it to ONNX and use [onnx-pack-NPU40](https://huggingface.co/kernels/Xylolabs/onnx-pack-NPU40).

## License

Xylolabs Proprietary License 1.0. See `LICENSE.txt` and `NOTICE.txt` in the build.

