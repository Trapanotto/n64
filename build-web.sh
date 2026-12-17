#!/usr/bin/env bash
# Build the N64 core as WebAssembly and copy it into web/pkg/:
#   n64_wasm.wasm     single-threaded (works everywhere)
#   n64_wasm_mt.wasm  threaded: shared memory, RDP renderer workers; used
#                     when the page is cross-origin isolated
# Both use the stable toolchain's prebuilt wasm32 std (no rebuilt std).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [ -n "${USERPROFILE:-}" ]; then
  export PATH="$USERPROFILE/.cargo/bin:$PATH"
fi
unset CARGO_TARGET_DIR

DST_DIR="$ROOT/web/pkg"
mkdir -p "$DST_DIR"

# simd128 (supported by all current browsers) lets the RSP vector unit use
# 128-bit SIMD (crates/n64-rsp/src/simd.rs) and enables auto-vectorisation.
RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128" \
  cargo build -p n64-wasm --release --target wasm32-unknown-unknown
cp "$ROOT/target/wasm32-unknown-unknown/release/n64_wasm.wasm" "$DST_DIR/n64_wasm.wasm"

# Threaded build, in its own target dir (different RUSTFLAGS). The prebuilt
# std is not compiled with atomics, so the RDP worker side avoids std
# entirely (no allocation, locks, thread locals or panics; see
# crates/n64-rdp/src/pool.rs); --no-check-features lets it link. Memory is
# imported (shared with the worker instances); data segments are
# initialised once by __wasm_init_memory; each worker gets its own stack
# via the exported __stack_pointer.
MT_FLAGS="-C target-feature=+atomics,+bulk-memory,+mutable-globals,+simd128"
for a in --shared-memory --import-memory --max-memory=1073741824 \
         --no-check-features --export=__stack_pointer; do
  MT_FLAGS="$MT_FLAGS -C link-arg=$a"
done
RUSTFLAGS="${RUSTFLAGS:-} $MT_FLAGS" CARGO_TARGET_DIR="$ROOT/target/wasm-mt" \
  cargo build -p n64-wasm --features threads --release --target wasm32-unknown-unknown
cp "$ROOT/target/wasm-mt/wasm32-unknown-unknown/release/n64_wasm.wasm" "$DST_DIR/n64_wasm_mt.wasm"

echo "Copied $(wc -c < "$DST_DIR/n64_wasm.wasm") bytes to web/pkg/n64_wasm.wasm"
echo "Copied $(wc -c < "$DST_DIR/n64_wasm_mt.wasm") bytes to web/pkg/n64_wasm_mt.wasm"
