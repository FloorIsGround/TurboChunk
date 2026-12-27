#!/usr/bin/env bash
# Runs interleaved Stock vs Turbo CPU (1T / 24T) vs CUDA GPU (Exact FP64 / Fast FP32)
# chunk generation benchmarks, plus verifies graceful CPU fallback when CUDA is absent.
# All temporary staging directories are automatically cleaned up on exit.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.blood/bin:$HOME/.local/bin:$PATH"
export BLOOD_CC="${BLOOD_CC:-$HOME/.local/bin/clang-blood}"

CUDA_SO="$ROOT/native/chunk_turbo_cuda/build/libchunk_turbo_cuda.so"
if command -v nvcc >/dev/null 2>&1; then
    NEED_CUDA_BUILD=0
    if [[ ! -f "$CUDA_SO" ]]; then
        NEED_CUDA_BUILD=1
    else
        for src in "$ROOT"/native/chunk_turbo_cuda/*.h "$ROOT"/native/chunk_turbo_cuda/*.cu "$ROOT"/native/chunk_turbo_cuda/build.sh; do
            if [[ "$src" -nt "$CUDA_SO" ]]; then
                NEED_CUDA_BUILD=1
                break
            fi
        done
    fi
    if [[ "$NEED_CUDA_BUILD" == "1" ]]; then
        "$ROOT/native/chunk_turbo_cuda/build.sh"
    fi
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/chunk-turbo-bench.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

WS="$TMP/ws"
mkdir -p "$WS/mods" "$WS/native" "$WS/bench"
cp -R "$HOME/.local/share/marrow/sdk"/* "$WS/"
cp -R "$ROOT/mods/chunk_turbo_lib" "$WS/mods/chunk_turbo_lib"
cp -R "$ROOT/native/chunk_turbo_gpu" "$WS/native/chunk_turbo_gpu"
cp -R "$ROOT/bench/hybrid_bench" "$WS/bench/hybrid_bench"
cp -R "$ROOT/bench/multiplayer_bench" "$WS/bench/multiplayer_bench"
sed -i 's|unloaded: \["marrow.blood"\]|unloaded: ["mods/chunk_turbo_lib/marrow.blood"]|' "$WS/mods/chunk_turbo_lib/package.blood"
python3 - "$WS/workspace.blood" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
t = p.read_text()
idx = t.rfind("]")
before = t[:idx].rstrip()
if not before.endswith(","): before += ","
p.write_text(before + '\n        "mods/chunk_turbo_lib",\n        "native/chunk_turbo_gpu",\n        "bench/hybrid_bench",\n        "bench/multiplayer_bench"\n    ]\n}\n')
PY

echo "==> Compiling hybrid & 16-player benchmarks (--opt 3 --lto thin)..."
(cd "$WS" && blood build chunk_turbo_hybrid_bench.main --opt 3 --lto thin --db "$TMP/db" -o "$TMP/hybrid_bench")
(cd "$WS" && blood build chunk_turbo_mp_bench.main --opt 3 --lto thin --db "$TMP/db" -o "$TMP/mp_bench")

echo "==> Running full CPU + CUDA interleaved benchmark..."
if [[ -f "$CUDA_SO" ]]; then
    CHUNK_TURBO_CUDA_LIB="$CUDA_SO" "$TMP/hybrid_bench"
    echo "==> Running 16-player scattered-world benchmark..."
    CHUNK_TURBO_CUDA_LIB="$CUDA_SO" "$TMP/mp_bench"
else
    "$TMP/hybrid_bench"
    echo "==> Running 16-player scattered-world benchmark..."
    "$TMP/mp_bench"
fi

if [[ "${VERIFY_CPU_FALLBACK:-0}" == "1" ]]; then
    echo "==> Verifying graceful CPU-only fallback (CHUNK_TURBO_DISABLE_CUDA=1)..."
    CHUNK_TURBO_DISABLE_CUDA=1 "$TMP/hybrid_bench" > "$TMP/fallback.log"
    grep -q "graceful CPU fallback active" "$TMP/fallback.log"
    sed -n '1,10p' "$TMP/fallback.log"
    CHUNK_TURBO_DISABLE_CUDA=1 "$TMP/mp_bench" > "$TMP/mp_fallback.log"
    grep -q "CPU-only multi-player benchmark" "$TMP/mp_fallback.log"
    sed -n '1,6p' "$TMP/mp_fallback.log"
fi
