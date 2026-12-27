# Experimental Branch: Certified Speculative Mixed-Precision → Exact FP64

> **Branch:** `exp/speculative-mixed-precision` (experimental — `main` remains untouched on standard Exact FP64 / Fast FP32)

This branch tests a **"speculate-and-verify"** chunk-generation architecture for consumer NVIDIA GPUs (where FP64 runs at `1/64` of FP32 throughput on Ada Lovelace / Ampere):

1. **Exact FP64 Coordinate Range-Reduction (zero far-coord drift):** Before entering the low-precision path, every lattice sample computes exact IEEE-754 FP64 `floor(x + xo)` and fractional offset `rx = (float)(dx - fx)`. Coordinates remain bit-exact even at `x = ±30,000,000` blocks.
2. **Wide 8-Slab Parallel Speculation Wave:** Up to `225` threads per block speculate **8 vertical slabs simultaneously** in low precision (`FP32`, `INT16 Q15`, `FP16 __half2`, `INT8 Q7`, or `FP8 e4m3`), propagating a **sound conservative error interval `[lo, hi]`** through the compiled `DensityGraph` and cave threshold check (`cv + ce < cave_thresh`).
3. **Certified Early-Accept + Warp-Compacted Exact IEEE-754 FP64 Refinement:**
   - Any cell whose 8 corners are **provably sign-uniform** (all `lo > 0` solid or all `hi <= 0` air, or provably uncarved) is accepted immediately with **zero FP64 Perlin calls**.
   - Only uncertain/boundary corners are compacted into a dense shared-memory worklist (`s_refine_list[]`) and evaluated cooperatively across full 32-thread warps in **exact IEEE-754 FP64 (`--fmad=false`)**, guaranteeing **100% bit-exact `BLAKE3` parity** with stock CPU `worldgen.generate_chunk_full`.

## Empirical Perlin3D Error Probe (`131,072` points, up to `±10,000,000` coords)

| Speculative Tier | Representation | Empirical Max Error vs FP64 | Certified Bound (`±ε`) | Status |
|---|---|---:|---:|---|
| **`FP32`** | IEEE-754 `float` (24-bit mantissa) | `1.82e-6` | `2.00e-5` | PASS |
| **`INT16 (Q15)`** | Signed 15-bit fixed-point integer | `2.25e-3` | `3.00e-3` | PASS |
| **`FP16 (__half2)`** | Native CUDA 2-wide `__half2` SIMD | `7.98e-3` | `2.00e-2` | PASS |
| **`INT8 (Q7)`** | Signed 7-bit fixed-point integer | `4.62e-2` | `1.00e-1` | PASS |
| **`FP8 (e4m3)`** | Native CUDA 12 `__nv_fp8_e4m3` (3-bit mantissa) | `1.83e-1` | `3.50e-1` | PASS |

## Verified Shootout Results (RTX 4070 Ti `sm_89` + Ryzen 9 9900X `.Half` 12T)

Measured on **1,024 chunks (`32×32`) × 3 rounds** per tier, 2-stream ragged `u8` pipeline, CPU finish capped at `.Half` (12/24 threads), via `./tools/run-speculative-bench.sh`:

### Overworld `H=384` (`-64..320`)

| Mode | GPU Kernel (µs/ch) | Kernel Speedup | Full E2E (µs/ch) | E2E Throughput | E2E Speedup | `BLAKE3` Near / Far (`±1M`) | Accept (Dens / Carve) |
|---|---:|---:|---:|---:|---:|---|---:|
| **Exact FP64 (baseline)** | `11.95 µs` | `1.00×` | `17.14 µs` | `58,336 ch/s` | `1.00×` | `32/32` · `16/16` | N/A |
| **Spec `FP32 → FP64`** | **`6.86 µs`** | **`1.74×`** | **`11.01 µs`** | **`90,835 ch/s`** | **`1.56×`** | **`32/32` · `16/16`** | `61.2%` / `21.3%` |
| **Spec `FP16 (__half2) → FP64`** | `7.20 µs` | `1.66×` | `11.39 µs` | `87,786 ch/s` | `1.50×` | **`32/32` · `16/16`** | `60.0%` / `15.5%` |
| **Spec `INT16 (Q15) → FP64`** | `7.27 µs` | `1.64×` | `11.89 µs` | `84,124 ch/s` | `1.44×` | **`32/32` · `16/16`** | `61.0%` / `20.5%` |
| **Spec `INT8 (Q7) → FP64`** | `7.33 µs` | `1.63×` | `12.19 µs` | `82,001 ch/s` | `1.41×` | **`32/32` · `16/16`** | `55.3%` / `0.3%` |
| **Spec `FP8 (e4m3) → FP64`** | `8.81 µs` | `1.36×` | `15.93 µs` | `62,791 ch/s` | `1.08×` | **`32/32` · `16/16`** | `40.9%` / `0.0%` |
| *Raw Fast FP32 (approx ref)* | *`3.77 µs`* | *`3.17×`* | *`6.87 µs`* | *`145,464 ch/s`* | *`2.49×`* | *`27/32` · **`0/16`*** | *N/A* |

### Floating Isles `H=128`

| Mode | GPU Kernel (µs/ch) | Kernel Speedup | Full E2E (µs/ch) | E2E Throughput | E2E Speedup | `BLAKE3` Near / Far (`±1M`) | Accept (Dens / Carve) |
|---|---:|---:|---:|---:|---:|---|---:|
| **Exact FP64 (baseline)** | `13.33 µs` | `1.00×` | `16.88 µs` | `59,234 ch/s` | `1.00×` | `32/32` · `16/16` | N/A |
| **Spec `FP32 → FP64`** | **`5.34 µs`** | **`2.49×`** | `9.43 µs` | `106,098 ch/s` | `1.79×` | **`32/32` · `16/16`** | `72.6%` / `54.7%` |
| **Spec `INT16 (Q15) → FP64`** | `5.81 µs` | `2.29×` | **`7.80 µs`** | **`128,150 ch/s`** | **`2.16×`** | **`32/32` · `16/16`** | `72.2%` / `53.8%` |
| **Spec `FP16 (__half2) → FP64`** | `5.89 µs` | `2.26×` | `8.91 µs` | `112,182 ch/s` | `1.89×` | **`32/32` · `16/16`** | `70.0%` / `48.8%` |
| **Spec `INT8 (Q7) → FP64`** | `6.72 µs` | `1.98×` | `9.31 µs` | `107,461 ch/s` | `1.81×` | **`32/32` · `16/16`** | `60.1%` / `28.2%` |
| **Spec `FP8 (e4m3) → FP64`** | `9.68 µs` | `1.38×` | `13.72 µs` | `72,897 ch/s` | `1.23×` | **`32/32` · `16/16`** | `39.2%` / `0.0%` |
| *Raw Fast FP32 (approx ref)* | *`4.40 µs`* | *`3.03×`* | *`7.27 µs`* | *`137,467 ch/s`* | *`2.32×`* | *`31/32` · **`0/16`*** | *N/A* |

## Key Findings

- **Sweet spot: `FP32`, `INT16 (Q15)`, and `FP16 (__half2)`** — All three achieve **1.64×–1.74× GPU kernel speedup** on `Overworld H=384` and **2.26×–2.49× GPU kernel speedup** on `Floating Isles H=128`, pushing bit-exact E2E throughput to **`90.8k ch/s`** (Overworld `H=384`) and **`106k–128k ch/s`** (Floating Isles `H=128`) with **100% bit-exact `BLAKE3`** even at `x = ±1,000,000` blocks.
- **Why `FP32` wins overall:** Because `FP32` already has full-rate native ALU throughput on `sm_89` AND a `100×` tighter certified bound (`2e-5` vs `3e-3` / `2e-2`), it achieves the highest acceptance rate (`61.2%` / `72.6%` density, `21.3%` / `54.7%` carve) without any quantization conversion overhead.
- **Why `INT16 (Q15)` beat `FP16` in accuracy:** Uniform 15-bit integer spacing across `[0, 1]` holds `max_err = 2.25e-3` vs `FP16`'s `7.98e-3` (10-bit mantissa), matching `FP32`'s acceptance rate within `0.2%–0.9%` while running purely on integer ALUs.
- **Precision floor at 8-bit (`INT8` / `FP8`):** `INT8 (Q7)` (`±0.10` bound) collapses Overworld cave carve acceptance to `0.3%`, and `FP8 (e4m3)` (`±0.35` bound, 3-bit mantissa) drops cave carve acceptance to `0.0%` while paying scalar conversion overhead outside Tensor Cores — proving that `16–32` bits is the practical floor for speculative Perlin noise.

## Running the Shootout

```bash
./tools/run-speculative-bench.sh
```
