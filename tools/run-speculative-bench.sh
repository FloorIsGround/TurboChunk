#!/usr/bin/env bash
# Builds CUDA ABI v4 (including certified speculative FP32/INT16/FP16/INT8/FP8 -> FP64 kernels)
# and runs the speculative mixed-precision shootout benchmark with automatic temp cleanup.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.blood/bin:$HOME/.local/bin:$PATH"
export BLOOD_CC="${BLOOD_CC:-$HOME/.local/bin/clang-blood}"

"$ROOT/native/chunk_turbo_cuda/build.sh"
CUDA_SO="$ROOT/native/chunk_turbo_cuda/build/libchunk_turbo_cuda.so"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/chunk-turbo-spec.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

WS="$TMP/ws"
mkdir -p "$WS/mods" "$WS/native" "$WS/bench"
cp -R "$HOME/.local/share/marrow/sdk"/* "$WS/"
cp -R "$ROOT/mods/chunk_turbo_lib" "$WS/mods/chunk_turbo_lib"
cp -R "$ROOT/native/chunk_turbo_gpu" "$WS/native/chunk_turbo_gpu"
cp -R "$ROOT/bench/speculative_bench" "$WS/bench/speculative_bench"
sed -i 's|unloaded: \["marrow.blood"\]|unloaded: ["mods/chunk_turbo_lib/marrow.blood"]|' "$WS/mods/chunk_turbo_lib/package.blood"
python3 - "$WS/workspace.blood" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
t = p.read_text()
idx = t.rfind("]")
before = t[:idx].rstrip()
if not before.endswith(","): before += ","
p.write_text(before + '\n        "mods/chunk_turbo_lib",\n        "native/chunk_turbo_gpu",\n        "bench/speculative_bench"\n    ]\n}\n')
PY

echo "==> Compiling speculative mixed-precision shootout (--opt 3 --lto thin)..."
(cd "$WS" && blood build chunk_turbo_spec_bench.main --opt 3 --lto thin --db "$TMP/db" -o "$TMP/spec_bench")

echo "==> Running speculative mixed-precision shootout..."
CHUNK_TURBO_CUDA_LIB="$CUDA_SO" "$TMP/spec_bench"
