# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
import torch
from kernels import get_kernel

repo = "Xylolabs/host-simd-NPU40"
op = get_kernel(repo, version=1, backend="cpu", trust_remote_code=[repo])
x = torch.randn(2, 128)
torch.testing.assert_close(op.fwht(op.fwht(x, 64), 64), x)
