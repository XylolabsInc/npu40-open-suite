# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "kernels",
#     "numpy",
#     "torch",
# ]
# ///
# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""npu40-gemm: compile an INT8 GEMM to .n40, run n40c validate + n40c sim, and compare with float64.

  N40C_BIN=/path/to/n40c python example.py
"""

import torch
from kernels import get_kernel

REPO = "Xylolabs/gemm-NPU40"
npu40_gemm = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

g = torch.Generator().manual_seed(0)
w = torch.randn(128, 64, generator=g) * 0.1
b = torch.randn(128, generator=g) * 0.05
calib = torch.randn(16, 64, generator=g)
x = torch.randn(1, 64, generator=g)

with npu40_gemm.prepare_weight(w, b, bits=8, quant="mse", mode="single", n40_version=7, calib=calib) as compiled:
    rep = npu40_gemm.validate(compiled)
    y = npu40_gemm.linear(x, compiled, backend="sim")
    ref = npu40_gemm.reference(x, compiled)
    cos = torch.nn.functional.cosine_similarity(y.double().flatten(), ref.flatten(), dim=0).item()
    print(f"npu40-gemm example: N40v{rep['format_version']} words={rep['words']} cosine={cos:.6f}")
    assert rep["passed"] and cos > 0.99, (rep, cos)
