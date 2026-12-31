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
"""npu40-onnx-pack: compile a 2-input ONNX graph to .n40pack, verify digests, and run on --cpu-sim.

  N40C_BIN=/path/to/n40c NPU40_RT_BIN=/path/to/npu40-rt python example.py
"""

import torch
from kernels import get_kernel

REPO = "Xylolabs/onnx-pack-NPU40"
op = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

g = torch.Generator().manual_seed(0)
wa = torch.randn(64, 64, generator=g) * 0.1
wb = torch.randn(64, 64, generator=g) * 0.1
wo = torch.randn(64, 64, generator=g) * 0.1
onnx_bytes = op.emit_multi_input_mlp_onnx(wa, wb, wo)

xa = torch.randn(1, 64, generator=g)
xb = torch.randn(1, 64, generator=g)
calib_a = torch.randn(16, 64, generator=g)
calib_b = torch.randn(16, 64, generator=g)

with op.compile_onnx_pack(onnx_bytes, calib=[calib_a, calib_b], bits=8, mode="global8") as pack:
    meta = op.validate_pack(pack)
    outs, metrics = op.run(pack, [xa, xb], backend="cpu-sim", return_metrics=True)
    ref = torch.relu(xa.double() @ wa.double().T + xb.double() @ wb.double().T) @ wo.double().T
    cos = torch.nn.functional.cosine_similarity(outs[0].double().flatten(), ref.flatten(), dim=0).item()
    print(f"npu40-onnx-pack example: entries={len(meta['manifest']['entries'])} npu_mac_pct={metrics['npu_mac_pct']:.1f}% cosine={cos:.6f}")
    assert cos > 0.99, cos
