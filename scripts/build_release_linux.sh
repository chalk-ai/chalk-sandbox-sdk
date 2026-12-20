#!/usr/bin/env bash
# Run inside the manylinux or rust-musl-cross image with verified tools mounted read-only.
set -euo pipefail

target=$1
compatibility=$2
python_version=$3

export PATH="/opt/release-tools/bin:$HOME/.cargo/bin:$PATH"
export PROTOC=/opt/release-tools/bin/protoc
export PROTOC_INCLUDE=/opt/release-tools/include
"$PROTOC" --version
maturin --version

if ! command -v git >/dev/null || ! command -v patchelf >/dev/null; then
    if command -v apt-get >/dev/null; then
        apt-get update
        apt-get install -y --no-install-recommends git patchelf
    else
        dnf install -y git patchelf
    fi
fi

if ! command -v rustup >/dev/null; then
    curl -fsSL --retry 3 --connect-timeout 10 --max-time 60 https://sh.rustup.rs -o /tmp/rustup.sh
    sh /tmp/rustup.sh -y --default-toolchain none
fi
rustup toolchain install "$RUST_VERSION" --profile minimal --target "$target" --no-self-update --no-update
export RUSTUP_TOOLCHAIN="$RUST_VERSION"

git config --global url."https://x-access-token:${CHALK_PRIVATE_READ_TOKEN}@github.com/chalk-ai/chalk-private.git".insteadOf "https://github.com/chalk-ai/chalk-private.git"
maturin build --release --locked --out dist --target "$target" --manylinux "$compatibility" -i "python$python_version"
