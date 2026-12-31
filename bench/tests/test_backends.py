# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
import ctypes
from array import array
import unittest
from unittest import mock

from bench import backends


class FakeFunction:
    def __init__(self, function):
        self.function = function

    def __call__(self, *args):
        return self.function(*args)


class FakeLibrary:
    def __init__(self, output_count=1):
        self.calls = []
        self.output_count = output_count
        for name, function in {
            "npu40_open_rt_version": lambda: b"0.1.fake",
            "npu40_open_rt_last_error": lambda: b"fake error",
            "npu40_open_rt_inspect_n40": self.inspect,
            "npu40_open_rt_open_device": self.open,
            "npu40_open_rt_close": lambda handle: self.calls.append(("close", handle)),
            "npu40_open_rt_load_model": self.load,
            "npu40_open_rt_unload_model": lambda handle: self.calls.append(
                ("unload", handle)
            ),
            "npu40_open_rt_infer_f32": self.infer,
        }.items():
            setattr(self, name, FakeFunction(function))

    def inspect(self, path, checksums, info):
        value = ctypes.cast(info, ctypes.POINTER(backends.N40Info)).contents
        value.num_inputs = 1
        value.num_outputs = self.output_count
        return 0

    def open(self, path):
        self.calls.append(("open", path))
        return 17

    def load(self, handle, path, mode):
        self.calls.append(("load", mode))
        return 23

    def infer(self, handle, inputs, input_len, outputs, output_cap, written):
        self.calls.append(("infer", list(inputs)[:input_len]))
        for i in range(output_cap):
            outputs[i] = i + 1
        ctypes.cast(
            written, ctypes.POINTER(ctypes.c_size_t)
        ).contents.value = output_cap
        return 0


class BackendTests(unittest.TestCase):
    def test_open_ffi_modes_data_and_lifetime(self):
        for mode, expected in backends.MODES.items():
            lib = FakeLibrary()
            with mock.patch.object(backends.ctypes, "CDLL", return_value=lib):
                backend = backends.OpenBackend(
                    "fake.so", "/fake/device", "x.n40", mode, 3
                )
                prepared = backend.prepare(array("f", [1, 2]).tobytes(), [1, 2])
                self.assertEqual(
                    backend.outputs(backend.infer(prepared)), [[1.0, 2.0, 3.0]]
                )
                self.assertIn(("load", expected), lib.calls)
                self.assertIn(("infer", [1.0, 2.0]), lib.calls)
                backend.close()
                backend.close()
                self.assertEqual(lib.calls[-2:], [("unload", 23), ("close", 17)])

    def test_open_rejects_unsupported_multi_output_before_opening(self):
        lib = FakeLibrary(output_count=2)
        with mock.patch.object(backends.ctypes, "CDLL", return_value=lib):
            with self.assertRaisesRegex(ValueError, "first output"):
                backends.OpenBackend("fake.so", "/fake/device", "x.n40", "single", 3)
        self.assertEqual(lib.calls, [])


if __name__ == "__main__":
    unittest.main()
