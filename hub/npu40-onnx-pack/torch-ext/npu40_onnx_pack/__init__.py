# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""npu40-onnx-pack: PCIe NPU card multi-input ONNX-to-.n40pack (onnx_pack_v1)
compiler, bundle inspector, and runner wrapping `n40c compile-onnx-pack` and `npu40-rt pack-onnx`.
"""

import json
import os
import shutil
import subprocess
import tempfile
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ._onnx_emit import emit_multi_input_mlp_onnx as _emit_multi_input_mlp_onnx

__all__ = [
    "Npu40OnnxPack",
    "compile_onnx_pack",
    "emit_multi_input_mlp_onnx",
    "find_npu40_rt",
    "find_n40c",
    "inspect",
    "run",
    "validate_pack",
]

_PACK_WEIGHTS = ("minmax", "mse")
_PACK_MODES = ("single", "global4", "global8")
_BACKENDS = ("auto", "device", "cpu-sim", "mock")


def _to_numpy_f32(t: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        return np.ascontiguousarray(t.detach().to(device="cpu", dtype=torch.float32).numpy())
    return np.ascontiguousarray(np.asarray(t, dtype=np.float32))


def find_n40c(n40c_bin: Optional[Union[str, os.PathLike]] = None) -> str:
    """Locate `n40c` via explicit path, N40C_BIN, PATH, or ~/.local/bin."""
    for c in (
        n40c_bin,
        os.environ.get("N40C_BIN"),
        shutil.which("n40c"),
        str(Path.home() / ".local" / "bin" / "n40c"),
    ):
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return str(Path(c))
    raise FileNotFoundError(
        "npu40-onnx-pack: `n40c` binary not found; install npu40-open-suite or set N40C_BIN"
    )


def find_npu40_rt(npu40_rt_bin: Optional[Union[str, os.PathLike]] = None) -> str:
    """Locate `npu40-rt` via explicit path, NPU40_RT_BIN, PATH, or ~/.local/bin."""
    for c in (
        npu40_rt_bin,
        os.environ.get("NPU40_RT_BIN"),
        shutil.which("npu40-rt"),
        str(Path.home() / ".local" / "bin" / "npu40-rt"),
    ):
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return str(Path(c))
    raise FileNotFoundError(
        "npu40-onnx-pack: `npu40-rt` binary not found; install npu40-open-suite or set NPU40_RT_BIN"
    )


def emit_multi_input_mlp_onnx(
    w_a: Union[torch.Tensor, np.ndarray],
    w_b: Union[torch.Tensor, np.ndarray],
    w_out: Union[torch.Tensor, np.ndarray],
    b_a: Optional[Union[torch.Tensor, np.ndarray]] = None,
    b_b: Optional[Union[torch.Tensor, np.ndarray]] = None,
    b_out: Optional[Union[torch.Tensor, np.ndarray]] = None,
) -> bytes:
    """Emit a 2-input ONNX protobuf (`relu(xa Wa^T + xb Wb^T) @ Wo^T`) without the `onnx` package."""
    return _emit_multi_input_mlp_onnx(
        _to_numpy_f32(w_a),
        _to_numpy_f32(w_b),
        _to_numpy_f32(w_out),
        _to_numpy_f32(b_a) if b_a is not None else None,
        _to_numpy_f32(b_b) if b_b is not None else None,
        _to_numpy_f32(b_out) if b_out is not None else None,
    )


class Npu40OnnxPack:
    """Handle to a compiled `.n40pack` (`onnx_pack_v1`) multi-input PCIe NPU card bundle."""

    def __init__(
        self,
        pack_path: Path,
        summary: Dict[str, Any],
        *,
        owned_dir: Optional[Path] = None,
    ):
        self.pack_path = Path(pack_path)
        self.summary = summary
        self.input_shapes: List[List[int]] = summary.get("input_shapes", [])
        self.output_shapes: List[List[int]] = summary.get("output_shapes", [])
        self._owned_dir = owned_dir
        self._finalizer = (
            weakref.finalize(self, shutil.rmtree, str(owned_dir), True)
            if owned_dir is not None
            else None
        )

    def cleanup(self) -> None:
        """Remove temporary bundle directory if owned by this handle."""
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()

    def __enter__(self) -> "Npu40OnnxPack":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()


def _pack_path_of(pack: Union[Npu40OnnxPack, str, os.PathLike]) -> Path:
    if isinstance(pack, Npu40OnnxPack):
        return pack.pack_path
    return Path(pack)


def compile_onnx_pack(
    onnx_model: Union[str, os.PathLike, bytes],
    output_path: Optional[Union[str, os.PathLike]] = None,
    *,
    calib: Optional[
        Union[
            str,
            os.PathLike,
            torch.Tensor,
            np.ndarray,
            Sequence[Union[str, os.PathLike, torch.Tensor, np.ndarray]],
        ]
    ] = None,
    calib_samples: int = 4,
    weights: str = "mse",
    bits: int = 8,
    mode: str = "global8",
    max_m_chunk: int = 512,
    min_npu_macs: int = 0,
    out_headroom: float = 1.35,
    a16_linear: bool = False,
    n40c_bin: Optional[Union[str, os.PathLike]] = None,
) -> Npu40OnnxPack:
    """Compile a single- or multi-input ONNX model into an NPU-executable `.n40pack` bundle."""
    if bits not in (4, 8):
        raise ValueError(f"npu40-onnx-pack: bits must be 4 or 8, got {bits}")
    if weights not in _PACK_WEIGHTS:
        raise ValueError(f"npu40-onnx-pack: weights {weights!r} not in {_PACK_WEIGHTS}")
    if mode not in _PACK_MODES:
        raise ValueError(f"npu40-onnx-pack: mode {mode!r} not in {_PACK_MODES}")

    n40c = find_n40c(n40c_bin)
    owned_dir: Optional[Path] = None
    if output_path is not None:
        pack_path = Path(output_path)
        pack_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        owned_dir = Path(tempfile.mkdtemp(prefix="npu40-onnx-pack-"))
        pack_path = owned_dir / "model.n40pack"

    with tempfile.TemporaryDirectory(prefix="npu40-onnx-pack-build-") as td:
        td_path = Path(td)
        if isinstance(onnx_model, (bytes, bytearray)):
            model_path = td_path / "model.onnx"
            model_path.write_bytes(bytes(onnx_model))
        else:
            model_path = Path(onnx_model)

        json_out = td_path / "summary.json"
        cmd = [
            n40c,
            "compile-onnx-pack",
            str(model_path),
            "-o",
            str(pack_path),
            "--weights",
            weights,
            "--bits",
            str(bits),
            "--mode",
            mode,
            "--max-m-chunk",
            str(max_m_chunk),
            "--min-npu-macs",
            str(min_npu_macs),
            "--out-headroom",
            str(out_headroom),
            "--json-out",
            str(json_out),
        ]
        if a16_linear:
            cmd.append("--a16-linear")

        if calib is not None:
            calib_list = (
                [calib]
                if isinstance(calib, (str, os.PathLike, torch.Tensor, np.ndarray))
                else list(calib)
            )
            for idx, c in enumerate(calib_list):
                if isinstance(c, (str, os.PathLike)):
                    cpath = Path(c)
                else:
                    cpath = td_path / f"calib_{idx}.npy"
                    np.save(cpath, _to_numpy_f32(c))
                cmd.extend(["--calib", str(cpath)])
        else:
            cmd.extend(["--calib-samples", str(calib_samples)])

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            if owned_dir is not None:
                shutil.rmtree(owned_dir, ignore_errors=True)
            raise RuntimeError(
                f"npu40-onnx-pack: `n40c compile-onnx-pack` failed (exit {proc.returncode}):\n"
                f"{proc.stderr or proc.stdout}"
            )
        summary = json.loads(json_out.read_text(encoding="utf-8"))
        summary["output"] = str(pack_path)

    return Npu40OnnxPack(pack_path=pack_path, summary=summary, owned_dir=owned_dir)


def run(
    pack: Union[Npu40OnnxPack, str, os.PathLike],
    inputs: Optional[
        Union[
            torch.Tensor,
            np.ndarray,
            str,
            os.PathLike,
            Sequence[Union[torch.Tensor, np.ndarray, str, os.PathLike]],
        ]
    ] = None,
    *,
    backend: str = "cpu-sim",
    device: str = "/dev/npu40_0",
    banks: int = 4,
    timeout_ms: int = 10_000,
    no_mmap_imem: bool = False,
    warmup: int = 1,
    iters: int = 1,
    return_metrics: bool = False,
    npu40_rt_bin: Optional[Union[str, os.PathLike]] = None,
) -> Union[List[torch.Tensor], Tuple[List[torch.Tensor], Dict[str, Any]]]:
    """Execute a compiled `.n40pack` (`onnx_pack_v1`) via `npu40-rt pack-onnx`.

    `backend`: `"device"` (`/dev/npu40_0`), `"cpu-sim"` (exact host simulator), `"mock"` (MockDevice),
    or `"auto"` (`"device"` if `/dev/npu40_0` exists, else `"cpu-sim"`).
    """
    if backend not in _BACKENDS:
        raise ValueError(f"npu40-onnx-pack: backend {backend!r} not in {_BACKENDS}")
    chosen = backend
    if chosen == "auto":
        chosen = "device" if Path(device).exists() else "cpu-sim"

    rt = find_npu40_rt(npu40_rt_bin)
    pack_path = _pack_path_of(pack)

    with tempfile.TemporaryDirectory(prefix="npu40-onnx-pack-run-") as td:
        td_path = Path(td)
        out_dir = td_path / "outs"
        cmd = [
            rt,
            "pack-onnx",
            str(pack_path),
            "--banks",
            str(banks),
            "--timeout-ms",
            str(timeout_ms),
            "--warmup",
            str(warmup),
            "--iters",
            str(iters),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
        if chosen == "cpu-sim":
            cmd.append("--cpu-sim")
        elif chosen == "mock":
            cmd.append("--mock")
        else:
            cmd.extend(["--device", device])
        if no_mmap_imem:
            cmd.append("--no-mmap-imem")

        if inputs is not None:
            in_list = (
                [inputs]
                if isinstance(inputs, (torch.Tensor, np.ndarray, str, os.PathLike))
                else list(inputs)
            )
            for idx, item in enumerate(in_list):
                if isinstance(item, (str, os.PathLike)):
                    ipath = Path(item)
                else:
                    ipath = td_path / f"in_{idx}.npy"
                    np.save(ipath, _to_numpy_f32(item))
                cmd.extend(["--inputs", str(ipath)])

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"npu40-onnx-pack: `npu40-rt pack-onnx` failed (exit {proc.returncode}):\n"
                f"{proc.stderr or proc.stdout}"
            )
        metrics = json.loads(proc.stdout)
        npy_files = sorted(
            out_dir.glob("*.npy"),
            key=lambda p: int(p.stem.split("_", 1)[0]) if p.stem.split("_", 1)[0].isdigit() else 0,
        )
        outputs = [torch.from_numpy(np.load(p).astype(np.float32, copy=False)) for p in npy_files]
        return (outputs, metrics) if return_metrics else outputs


def inspect(
    pack: Union[Npu40OnnxPack, str, os.PathLike],
    *,
    verify: bool = False,
    npu40_rt_bin: Optional[Union[str, os.PathLike]] = None,
    n40c_bin: Optional[Union[str, os.PathLike]] = None,
) -> Dict[str, Any]:
    """Inspect a `.n40pack` bundle via `npu40-rt bundle-inspect --json` (or `n40c inspect-bundle` fallback)."""
    pack_path = _pack_path_of(pack)
    try:
        rt = find_npu40_rt(npu40_rt_bin)
    except FileNotFoundError:
        rt = None

    if rt is not None:
        cmd = [rt, "bundle-inspect", str(pack_path), "--json"]
        if verify:
            cmd.append("--verify")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"npu40-onnx-pack: `npu40-rt bundle-inspect` failed (exit {proc.returncode}):\n"
                f"{proc.stderr or proc.stdout}"
            )
        return json.loads(proc.stdout)

    n40c = find_n40c(n40c_bin)
    cmd = [n40c, "inspect-bundle", str(pack_path)]
    if verify:
        cmd.append("--verify")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"npu40-onnx-pack: `n40c inspect-bundle` failed (exit {proc.returncode}):\n"
            f"{proc.stderr or proc.stdout}"
        )
    return {
        "path": str(pack_path),
        "verified": verify and ("Verify:   PASS" in proc.stdout),
        "stdout": proc.stdout,
    }


def validate_pack(
    pack: Union[Npu40OnnxPack, str, os.PathLike],
    *,
    npu40_rt_bin: Optional[Union[str, os.PathLike]] = None,
    n40c_bin: Optional[Union[str, os.PathLike]] = None,
) -> Dict[str, Any]:
    """Verify `.n40pack` header, manifest, TOC, chunk, and entry CRC-32 + SHA-256 digests."""
    info = inspect(pack, verify=True, npu40_rt_bin=npu40_rt_bin, n40c_bin=n40c_bin)
    manifest = info.get("manifest")
    if isinstance(manifest, dict):
        names = {e.get("name") for e in manifest.get("entries", [])}
        if "onnx_pack_plan.json" not in names:
            raise RuntimeError(
                "npu40-onnx-pack: bundle is missing `onnx_pack_plan.json` (not an onnx_pack_v1 archive)"
            )
    elif "onnx_pack_plan.json" not in info.get("stdout", ""):
        raise RuntimeError(
            "npu40-onnx-pack: bundle is missing `onnx_pack_plan.json` (not an onnx_pack_v1 archive)"
        )
    return info
