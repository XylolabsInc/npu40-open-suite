# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""C ABI adapter for the open runtime."""

from array import array
import ctypes
import os
import sys


MODES = {"single": 1, "multi": 2, "global4": 3, "global8": 4}


class N40Info(ctypes.Structure):
    _fields_ = [
        ("format_version", ctypes.c_uint16),
        ("num_inputs", ctypes.c_uint16),
        ("num_outputs", ctypes.c_uint16),
        ("num_kv_caches", ctypes.c_uint16),
        ("model_tag_id", ctypes.c_uint32),
        ("static_blob_count", ctypes.c_uint32),
        ("instruction_blob_count", ctypes.c_uint32),
        ("file_size", ctypes.c_uint64),
        ("ddr_required_bytes", ctypes.c_uint64),
    ]


class OpenBackend:
    def __init__(self, library_path, device_path, model_path, mode, output_elements):
        self.lib = ctypes.CDLL(str(library_path))
        lib = self.lib
        lib.npu40_open_rt_version.restype = ctypes.c_char_p
        lib.npu40_open_rt_last_error.restype = ctypes.c_char_p
        lib.npu40_open_rt_inspect_n40.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.POINTER(N40Info),
        ]
        lib.npu40_open_rt_inspect_n40.restype = ctypes.c_int32
        lib.npu40_open_rt_open_device.argtypes = [ctypes.c_char_p]
        lib.npu40_open_rt_open_device.restype = ctypes.c_void_p
        lib.npu40_open_rt_close.argtypes = [ctypes.c_void_p]
        lib.npu40_open_rt_load_model.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        lib.npu40_open_rt_load_model.restype = ctypes.c_void_p
        lib.npu40_open_rt_unload_model.argtypes = [ctypes.c_void_p]
        lib.npu40_open_rt_infer_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.npu40_open_rt_infer_f32.restype = ctypes.c_int32
        self.rt = self.model = None
        self.output_elements = output_elements
        self.output = (ctypes.c_float * output_elements)()
        info = N40Info()
        path = os.fsencode(model_path)
        if lib.npu40_open_rt_inspect_n40(path, 0, ctypes.byref(info)) != 0:
            self._error("inspect model")
        if info.num_inputs != 1 or info.num_outputs != 1:
            raise ValueError(
                "open C ABI exposes one input and only the first output; model must declare exactly one of each"
            )
        self.version = lib.npu40_open_rt_version().decode("utf-8")
        self.rt = lib.npu40_open_rt_open_device(os.fsencode(device_path))
        if not self.rt:
            self._error("open device")
        self.model = lib.npu40_open_rt_load_model(self.rt, path, MODES[mode])
        if not self.model:
            try:
                self._error("load model")
            finally:
                self.close()

    def _error(self, operation):
        message = self.lib.npu40_open_rt_last_error()
        raise RuntimeError(
            "{}: {}".format(
                operation,
                message.decode("utf-8", "replace") if message else "unknown error",
            )
        )

    def prepare(self, raw, shape):
        del shape
        values = array("f")
        values.frombytes(raw)
        if sys.byteorder != "little":
            values.byteswap()
        # Keep both the array and ctypes view alive for the duration of inference.
        return values, (ctypes.c_float * len(values)).from_buffer(values)

    def infer(self, prepared):
        values, data = prepared
        written = ctypes.c_size_t()
        rc = self.lib.npu40_open_rt_infer_f32(
            self.model,
            data,
            len(values),
            self.output,
            self.output_elements,
            ctypes.byref(written),
        )
        if rc:
            self._error("inference")
        if written.value != self.output_elements:
            raise ValueError("runtime output length differs from manifest")
        return self.output

    def outputs(self, result):
        return [list(result)]

    def close(self):
        if self.model:
            self.lib.npu40_open_rt_unload_model(self.model)
            self.model = None
        if self.rt:
            self.lib.npu40_open_rt_close(self.rt)
            self.rt = None
