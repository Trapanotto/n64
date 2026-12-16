#!/usr/bin/env bash
# Build the N64 core as WebAssembly and copy it into web/pkg/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [ -n "${USERPROFILE:-}" ]; then
  export PATH="$USERPROFILE/.cargo/bin:$PATH"
fi
unset CARGO_TARGET_DIR

# simd128 (supported by all current browsers) lets the RSP vector unit use
# 128-bit SIMD (crates/n64-rsp/src/simd.rs) and enables auto-vectorisation.
RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128" \
  cargo build -p n64-wasm --release --target wasm32-unknown-unknown

SRC="$ROOT/target/wasm32-unknown-unknown/release/n64_wasm.wasm"
DST_DIR="$ROOT/web/pkg"
mkdir -p "$DST_DIR"
cp "$SRC" "$DST_DIR/n64_wasm.wasm"

echo "Copied $(wc -c < "$DST_DIR/n64_wasm.wasm") bytes to web/pkg/n64_wasm.wasm"
