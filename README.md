<!-- SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">npu40-open-suite</h1>

Software stack for the PCIe NPU card and USB NPU stick, bundling the Linux kernel drivers, runtime, and compiler as pinned Git submodules with shared install scripts and `Makefile` targets.

## Repositories

| Path | Repository | Contents | License |
| --- | --- | --- | --- |
| `.` | [npu40-open-suite](https://github.com/XylolabsInc/npu40-open-suite) | `Makefile`, `scripts/`, `NOTICE`, and `LICENSE` | Proprietary 1.0 |
| `driver/` | [npu40-open-driver](https://github.com/XylolabsInc/npu40-open-driver) | Linux PCIe kernel driver `npu40_open.ko` (1.0.0) for PCIe NPU card | GPL-2.0-only |
| `driver-usb/` | [npu40-open-usb-driver](https://github.com/XylolabsInc/npu40-open-usb-driver) | Linux USB kernel driver `npu40_usb_open` (1.0.0) for USB NPU stick | GPL-2.0-only |
| `runtime/` | [npu40-open-runtime](https://github.com/XylolabsInc/npu40-open-runtime) | `npu40-rt` CLI and `libnpu40_open_rt` C library | Proprietary 1.0 |
| `compiler/` | [npu40-open-compiler](https://github.com/XylolabsInc/npu40-open-compiler) | `n40c` CLI compiler | Proprietary 1.0 |

## Quickstart

On Linux `x86_64`, install prebuilt `npu40-rt` and `n40c` binaries into `~/.local/bin` (requires `curl`, `tar`, and `sha256sum` or `shasum`):

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/npu40-open-suite/main/scripts/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
```

The installer verifies `SHA256SUMS.txt` and runs `npu40-rt selftest --mock` and a compiler smoke test (`n40c testgen`, `compile`, `validate`, and `check` on a generated linear ONNX model). See [npu40-open-runtime](https://github.com/XylolabsInc/npu40-open-runtime) and [npu40-open-compiler](https://github.com/XylolabsInc/npu40-open-compiler) for CLI and API usage.

## Build from source

Clone with submodules and install `npu40-rt` and `n40c` (default prefix `~/.local`):

```sh
git clone --recurse-submodules https://github.com/XylolabsInc/npu40-open-suite.git
cd npu40-open-suite
bash scripts/install.sh
```

`scripts/install.sh` also accepts `--prefix DIR`, `--with-driver`, `--with-ffi` (builds `libnpu40_open_rt` and header; source build only), and `--skip-test`.

## Drivers

Both kernel drivers target 64-bit little-endian Linux (`x86_64`, `aarch64`, kernels 5.15 through 7.0) and expose device nodes with mode `0660` and group `render`.

```sh
make install-driver      # PCIe NPU card: /dev/npu40_<N> (N = 0..255)
make install-driver-usb  # USB NPU stick: /dev/npu40_usb<N> (N = 0..7)
sudo usermod -aG render "$USER"
```

See [npu40-open-driver](https://github.com/XylolabsInc/npu40-open-driver) and [npu40-open-usb-driver](https://github.com/XylolabsInc/npu40-open-usb-driver) for kernel-header requirements, direct builds, module parameters, UAPI headers, and host-side unit tests.

## Make targets

| Target | Effect |
| --- | --- |
| `init` / `update` | Initialize submodules, or pull latest `main` commits |
| `build` / `build-all` | Build `runtime` and `compiler`; `build-all` also builds `driver` |
| `build-driver` / `build-runtime` / `build-compiler` | Build a single component (`KDIR` overrides kernel tree) |
| `install` / `install-driver` / `install-driver-usb` | Install `npu40-rt` and `n40c` (`PREFIX`), or install a driver via DKMS (`sudo`) |
| `doctor` / `quickstart` | Print toolchain and status; run mock self-test and compiler smoke |
| `check-versions` / `test` / `check` | Verify driver/mock version match, run release tests, run Clippy |
| `clean` / `help` | Clean build outputs; list all targets |

## License

The suite `Makefile`, `scripts/`, and documentation are licensed under the [Xylolabs Proprietary License 1.0](LICENSE) ([NOTICE](NOTICE)), allowing evaluation and non-commercial use in unmodified form. Submodules keep their own licenses (`GPL-2.0-only` for both drivers; Xylolabs Proprietary License 1.0 for runtime and compiler). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
