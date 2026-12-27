#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$DIR/build}"
mkdir -p "$OUT_DIR"

# Target CUDA compute capability (defaults to sm_89 / Ada Lovelace; override via CUDA_ARCH=sm_86 etc.).
# Minimum supported architecture: sm_50+ (atomicMax on shared memory and IEEE-754 double).
ARCH="${CUDA_ARCH:-sm_89}"

echo "==> Compiling exact IEEE-754 FP64 CUDA kernel (--fmad=false, -arch=$ARCH)..."
nvcc -O3 --fmad=false -arch="$ARCH" -Xcompiler -fPIC -c "$DIR/chunk_turbo_exact_f64.cu" -o "$OUT_DIR/exact_f64.o"

echo "==> Compiling certified speculative FP32/INT16/FP16/INT8/FP8 -> FP64 kernel (--fmad=false, -arch=$ARCH)..."
nvcc -O3 --fmad=false -arch="$ARCH" -Xcompiler -fPIC -c "$DIR/chunk_turbo_speculative.cu" -o "$OUT_DIR/speculative.o"

echo "==> Compiling full-rate FP32 CUDA kernel (--use_fast_math, -arch=$ARCH)..."
nvcc -O3 --use_fast_math -arch="$ARCH" -Xcompiler -fPIC -c "$DIR/chunk_turbo_fast_f32.cu" -o "$OUT_DIR/fast_f32.o"

echo "==> Compiling CUDA host manager..."
nvcc -O3 -arch="$ARCH" -Xcompiler -fPIC -c "$DIR/chunk_turbo_host.cu" -o "$OUT_DIR/host.o"

echo "==> Linking $OUT_DIR/libchunk_turbo_cuda.so..."
nvcc -shared -arch="$ARCH" \
    "$OUT_DIR/exact_f64.o" "$OUT_DIR/speculative.o" "$OUT_DIR/fast_f32.o" "$OUT_DIR/host.o" \
    -o "$OUT_DIR/libchunk_turbo_cuda.so" -lcudart

ls -lh "$OUT_DIR/libchunk_turbo_cuda.so"
