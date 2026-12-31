# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

CARGO ?= cargo
PREFIX ?= $(HOME)/.local
KDIR ?= /lib/modules/$(shell uname -r)/build

.PHONY: help init update build build-all install build-driver install-driver install-driver-usb build-runtime build-compiler doctor quickstart check-versions test check clean

help:
	@echo "npu40-open-suite targets:"
	@echo "  make init             Initialize and check out the driver, runtime, and compiler submodules"
	@echo "  make update           Pull latest main commits for all submodules"
	@echo "  make install          Build and install npu40-rt and n40c into PREFIX/bin ($(PREFIX)/bin)"
	@echo "  make build            Build runtime (npu40-rt) and compiler (n40c) in release mode"
	@echo "  make build-all        Build Linux PCIe kernel module, runtime, and compiler"
	@echo "  make build-driver     Build npu40_open.ko against KDIR=$(KDIR)"
	@echo "  make install-driver   Install npu40-open-driver via DKMS, udev, and modprobe (requires sudo)"
	@echo "  make install-driver-usb  Install npu40-open-usb-driver via DKMS, udev, and modprobe (requires sudo)"
	@echo "  make doctor           Check toolchain, binaries, driver, /dev/npu40_0, and mock device"
	@echo "  make quickstart       Run mock runtime self-test and compiler ONNX-to-N40 smoke"
	@echo "  make build-runtime    Build runtime/ (npu40-rt CLI and libnpu40_open_rt)"
	@echo "  make build-compiler   Build compiler/ (n40c CLI)"
	@echo "  make check-versions   Check that the runtime mock driver version matches the driver MODULE_VERSION"
	@echo "  make test             Run check-versions and the release tests for runtime and compiler"
	@echo "  make check            Run clippy across runtime and compiler workspaces"
	@echo "  make clean            Clean build outputs in driver, runtime, and compiler"

init:
	git submodule update --init --recursive

update:
	git submodule update --remote --merge

install:
	bash scripts/install.sh --prefix "$(PREFIX)"

build: build-runtime build-compiler

build-all: build-driver build-runtime build-compiler

build-driver:
	$(MAKE) -C driver KDIR="$(KDIR)"

install-driver:
	@test -f driver/install.sh || { echo "Run 'make init' first so driver/ is checked out."; exit 1; }
	sudo bash driver/install.sh

install-driver-usb:
	@test -f driver-usb/install.sh || { echo "Run 'make init' first so driver-usb/ is checked out."; exit 1; }
	sudo bash driver-usb/install.sh

build-runtime:
	$(CARGO) build --locked --release --manifest-path runtime/Cargo.toml

build-compiler:
	$(CARGO) build --locked --release --manifest-path compiler/Cargo.toml

doctor:
	@echo "=== Toolchain ==="
	@rustc --version 2>/dev/null || echo "rustc: missing"
	@cargo --version 2>/dev/null || echo "cargo: missing"
	@echo "=== Installed binaries ==="
	@command -v npu40-rt || ls -l "$(PREFIX)/bin/npu40-rt" runtime/target/release/npu40-rt 2>/dev/null || echo "npu40-rt: not built"
	@command -v n40c || ls -l "$(PREFIX)/bin/n40c" compiler/target/release/n40c 2>/dev/null || echo "n40c: not built"
	@echo "=== Driver and device ==="
	@lsmod 2>/dev/null | grep -q "^npu40_open " && echo "npu40_open: loaded" || echo "npu40_open: not loaded"
	@ls -l /dev/npu40_0 2>/dev/null || echo "/dev/npu40_0: missing"
	@echo "=== Runtime mock check ==="
	@if command -v npu40-rt >/dev/null 2>&1; then npu40-rt info --mock; elif [ -x "$(PREFIX)/bin/npu40-rt" ]; then "$(PREFIX)/bin/npu40-rt" info --mock; elif [ -x runtime/target/release/npu40-rt ]; then ./runtime/target/release/npu40-rt info --mock; fi

quickstart:
	@RT=$$(command -v npu40-rt || echo "$(PREFIX)/bin/npu40-rt"); \
	if [ ! -x "$$RT" ]; then RT=./runtime/target/release/npu40-rt; fi; \
	"$$RT" selftest --mock
	N40C=$$(command -v n40c || echo "$(PREFIX)/bin/n40c") bash compiler/scripts/quickstart.sh linear

check-versions:
	bash scripts/check-versions.sh

test: check-versions
	$(CARGO) test --locked --workspace --release --manifest-path runtime/Cargo.toml
	$(CARGO) test --locked --workspace --release --manifest-path compiler/Cargo.toml

check:
	$(CARGO) clippy --locked --workspace --all-targets --manifest-path runtime/Cargo.toml -- -D warnings
	$(CARGO) clippy --locked --workspace --all-targets --manifest-path compiler/Cargo.toml -- -D warnings

clean:
	$(CARGO) clean --manifest-path runtime/Cargo.toml
	$(CARGO) clean --manifest-path compiler/Cargo.toml
	-if [ -f driver/Makefile ] && [ -d "$(KDIR)" ]; then $(MAKE) -C driver KDIR="$(KDIR)" clean; fi
