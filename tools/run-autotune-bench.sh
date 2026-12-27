#!/usr/bin/env bash
# Builds CUDA + cross-vendor Vulkan Compute libraries and runs the 4-dimension
# Hardware Auto-Tuner across:
#   1. Full host (CPU + CUDA RTX 4070 Ti + Vulkan)
#   2. Vulkan-only on NVIDIA RTX 4070 Ti (CUDA disabled)
#   3. Vulkan-only on AMD RDNA2 (RADV RAPHAEL_MENDOCINO, if present!)
#   4. CPU-only fallback (CUDA + Vulkan disabled)
# All temporary staging directories are automatically cleaned up on exit.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.blood/bin:$HOME/.local/bin:$PATH"
export BLOOD_CC="${BLOOD_CC:-$HOME/.local/bin/clang-blood}"

CUDA_SO="$ROOT/native/chunk_turbo_cuda/build/libchunk_turbo_cuda.so"
if command -v nvcc >/dev/null 2>&1; then
    NEED_CUDA=0
    if [[ ! -f "$CUDA_SO" ]]; then NEED_CUDA=1; else
        for src in "$ROOT"/native/chunk_turbo_cuda/*.h "$ROOT"/native/chunk_turbo_cuda/*.cu "$ROOT"/native/chunk_turbo_cuda/build.sh; do
            if [[ "$src" -nt "$CUDA_SO" ]]; then NEED_CUDA=1; break; fi
        done
    fi
    if [[ "$NEED_CUDA" == "1" ]]; then "$ROOT/native/chunk_turbo_cuda/build.sh"; fi
fi

VK_SO="$ROOT/native/chunk_turbo_vulkan/build/libchunk_turbo_vulkan.so"
NEED_VK=0
if [[ ! -f "$VK_SO" ]]; then NEED_VK=1; else
    for src in "$ROOT"/native/chunk_turbo_vulkan/*.h "$ROOT"/native/chunk_turbo_vulkan/*.c "$ROOT"/native/chunk_turbo_vulkan/*.comp "$ROOT"/native/chunk_turbo_vulkan/build.sh; do
        if [[ "$src" -nt "$VK_SO" ]]; then NEED_VK=1; break; fi
    done
fi
if [[ "$NEED_VK" == "1" ]]; then "$ROOT/native/chunk_turbo_vulkan/build.sh"; fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/chunk-turbo-autotune.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

WS="$TMP/ws"
mkdir -p "$WS/mods" "$WS/native" "$WS/bench"
cp -R "$HOME/.local/share/marrow/sdk"/* "$WS/"
cp -R "$ROOT/mods/chunk_turbo_lib" "$WS/mods/chunk_turbo_lib"
cp -R "$ROOT/native/chunk_turbo_gpu" "$WS/native/chunk_turbo_gpu"
cp -R "$ROOT/bench/autotune_bench" "$WS/bench/autotune_bench"
sed -i 's|unloaded: \["marrow.blood"\]|unloaded: ["mods/chunk_turbo_lib/marrow.blood"]|' "$WS/mods/chunk_turbo_lib/package.blood"
python3 - "$WS/workspace.blood" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
t = p.read_text()
idx = t.rfind("]")
before = t[:idx].rstrip()
if not before.endswith(","): before += ","
p.write_text(before + '\n        "mods/chunk_turbo_lib",\n        "native/chunk_turbo_gpu",\n        "bench/autotune_bench"\n    ]\n}\n')
PY

echo "==> Compiling multi-vendor AutoTune benchmark (--opt 3 --lto thin)..."
(cd "$WS" && blood build chunk_turbo_autotune_bench.main --opt 3 --lto thin --db "$TMP/db" -o "$TMP/autotune_bench")

# Place built .so files next to the binary in a clean subdir to prove zero-env-var auto-discovery!
mkdir -p "$TMP/dist/native"
cp "$TMP/autotune_bench" "$TMP/dist/autotune_bench"
if [[ -f "$CUDA_SO" ]]; then cp "$CUDA_SO" "$TMP/dist/native/libchunk_turbo_cuda.so"; fi
if [[ -f "$VK_SO" ]]; then cp "$VK_SO" "$TMP/dist/native/libchunk_turbo_vulkan.so"; fi

echo ""
echo "=========================================================================="
echo "PROFILE 0: True Zero-Config (ZERO env vars, sibling native/*.so, skips Vulkan when CUDA present)"
echo "=========================================================================="
env -u CHUNK_TURBO_CUDA_LIB -u CHUNK_TURBO_VULKAN_LIB -u CHUNK_TURBO_BACKEND -u CHUNK_TURBO_THREADS -u CHUNK_TURBO_PROBE_ALL_GPUS \
    "$TMP/dist/autotune_bench"

echo ""
echo "=========================================================================="
echo "PROFILE 1: Full Multi-GPU Shootout (CHUNK_TURBO_PROBE_ALL_GPUS=1)"
echo "=========================================================================="
CHUNK_TURBO_PROBE_ALL_GPUS=1 "$TMP/dist/autotune_bench"

echo ""
echo "=========================================================================="
echo "PROFILE 2: Non-CUDA Vulkan Discrete GPU (CHUNK_TURBO_BACKEND=vulkan)"
echo "=========================================================================="
CHUNK_TURBO_BACKEND=vulkan "$TMP/dist/autotune_bench"

echo ""
echo "=========================================================================="
echo "PROFILE 3: Real AMD RDNA2 Hardware (CHUNK_TURBO_BACKEND=vulkan + DEVICE=amd)"
echo "=========================================================================="
CHUNK_TURBO_BACKEND=vulkan CHUNK_TURBO_VULKAN_DEVICE=amd "$TMP/dist/autotune_bench"

echo ""
echo "=========================================================================="
echo "PROFILE 4: Simple User Override (CHUNK_TURBO_BACKEND=cpu CHUNK_TURBO_THREADS=full)"
echo "=========================================================================="
CHUNK_TURBO_BACKEND=cpu CHUNK_TURBO_THREADS=full "$TMP/dist/autotune_bench"
