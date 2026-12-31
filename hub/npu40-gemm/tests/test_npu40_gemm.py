# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tests for Xylolabs/gemm-NPU40 loaded via kernels.get_kernel."""

import kernels
import pytest
import torch

REPO = "Xylolabs/gemm-NPU40"
npu40_gemm = kernels.get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])


def _cos(y: torch.Tensor, r: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(y.double().flatten(), r.double().flatten(), dim=0).item()


@pytest.mark.parametrize(
    "bits,quant,mode,n40_version,min_cos",
    [
        (8, "mse", "single", 7, 0.995),
        (4, "mse", "single", 8, 0.985),
        (8, "gptq", "global4", 7, 0.995),
        (8, "smoothquant", "global8", 7, 0.995),
        (8, "minmax", "multi", 7, 0.995),
    ],
)
def test_gemm_compile_validate_sim(bits, quant, mode, n40_version, min_cos):
    g = torch.Generator().manual_seed(10 + bits + n40_version)
    w = torch.randn(128, 64, generator=g) * 0.1
    b = torch.randn(128, generator=g) * 0.05
    calib = torch.randn(16, 64, generator=g)
    x = torch.randn(2, 64, generator=g)

    with npu40_gemm.prepare_weight(
        w, b, bits=bits, quant=quant, mode=mode, n40_version=n40_version, calib=calib
    ) as compiled:
        rep = npu40_gemm.validate(compiled)
        assert rep["passed"] and rep["errors"] == 0 and rep["format_version"] == n40_version
        y = npu40_gemm.linear(x, compiled, backend="sim")
        assert y.shape == (2, 128) and y.dtype == torch.float32
        ref = npu40_gemm.reference(x, compiled)
        cos = _cos(y, ref)
        print(f"ok npu40-gemm b={bits} q={quant} m={mode} v={n40_version}: cos={cos:.6f}", flush=True)
        assert cos > min_cos, (bits, quant, mode, cos)


def test_gemm_no_bias():
    g = torch.Generator().manual_seed(99)
    w = torch.randn(100, 48, generator=g) * 0.1
    calib = torch.randn(16, 48, generator=g)
    x = torch.randn(1, 48, generator=g)
    with npu40_gemm.prepare_weight(w, None, bits=8, quant="mse", mode="single", calib=calib) as compiled:
        rep = npu40_gemm.validate(compiled)
        assert rep["passed"]
        y = npu40_gemm.linear(x, compiled, backend="sim")
        assert y.shape == (1, 100)
        assert _cos(y, npu40_gemm.reference(x, compiled)) > 0.995
        assert torch.equal(y, npu40_gemm.linear(x, compiled))
        with pytest.raises(ValueError, match="onnx-pack-NPU40"):
            npu40_gemm.linear(x, compiled, backend="device")


def test_refusals():
    with pytest.raises(ValueError):
        npu40_gemm.prepare_weight(torch.zeros(64, 64), bits=3)
    with pytest.raises(ValueError):
        npu40_gemm.prepare_weight(torch.zeros(64, 64), quant="bogus")
    with pytest.raises(ValueError):
        npu40_gemm.prepare_weight(torch.zeros(64, 64), n40_version=6)
