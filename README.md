<!-- SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">npu40-open-suite</h1>

Software stack for the PCIe NPU card and USB NPU stick, bundling the Linux kernel drivers (`driver/`, `driver-usb/`), runtime (`runtime/`), and compiler (`compiler/`) as pinned Git submodules with shared install scripts and `Makefile` targets.

## Install

On Linux `x86_64`, install prebuilt `npu40-rt` and `n40c` binaries into `~/.local/bin` (requires `curl`, `tar`, and `sha256sum` or `shasum`):

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/npu40-open-suite/main/scripts/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
```

From source and drivers (64-bit little-endian Linux 5.15 through 7.0):

```sh
git clone --recurse-submodules https://github.com/XylolabsInc/npu40-open-suite.git
cd npu40-open-suite
bash scripts/install.sh      # accepts --prefix DIR, --with-driver, --with-ffi, --skip-test
make install-driver          # PCIe NPU card: /dev/npu40_<N>
make install-driver-usb      # USB NPU stick: /dev/npu40_usb<N>
sudo usermod -aG render "$USER"
```

## Documentation

Compiler, runtime, and driver documentation is in the [unified NPU documentation](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/README.md).

## License

The suite `Makefile`, `scripts/`, and documentation are licensed under the [Xylolabs Proprietary License 1.0](LICENSE) ([NOTICE](NOTICE)), allowing evaluation and non-commercial use in unmodified form. Submodules keep their own licenses (`GPL-2.0-only` for both drivers; `Apache-2.0` for runtime and compiler). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
