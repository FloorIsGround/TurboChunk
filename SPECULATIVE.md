# Experimental Branch: Certified Speculative Mixed-Precision → Exact FP64

> **Branch:** `exp/speculative-mixed-precision` (experimental — `main` remains untouched on standard Exact FP64 / Fast FP32)

This branch tests a **"speculate-and-verify"** chunk-generation architecture for consumer NVIDIA GPUs (where FP64 runs at `1/64` of FP32 throughput on Ada Lovelace / Ampere) across **all four built-in Minecraft `dimension_type` topologies** (`overworld`, `the_nether`, `the_end`, and `overworld_caves` — the 4th vanilla `dimension_type` in MC `26.4.1`, while Mojang's announced 4th gameplay dimension **The Sift** is slated for 2027):

1. **Exact FP64 Coordinate Range-Reduction (zero far-coord drift):** Every lattice sample computes exact IEEE-754 FP64 `floor(x + xo)` and fractional offset `rx = (float)(dx - fx)` before low-precision evaluation. Coordinates stay bit-exact even at `x = ±30,000,000` blocks.
2. **Wide 8-Slab Parallel Speculation Wave:** Up to `225` threads per block speculate **8 vertical slabs simultaneously** in low precision (`FP32`, `INT16 Q15`, `FP16 __half2`, `INT8 Q7`, or `FP8 e4m3`), propagating a **sound conservative error interval `[lo, hi]`** through the compiled `DensityGraph` and cave threshold check (`cv + ce < cave_thresh`).
3. **Certified Early-Accept + Warp-Compacted Exact IEEE-754 FP64 Refinement:**
   - Any cell whose 8 corners are **provably sign-uniform** (all `lo > 0` solid or all `hi <= 0` air, or provably uncarved) is accepted immediately with **zero FP64 Perlin calls**.
   - Only uncertain/boundary corners are compacted into a dense shared-memory worklist (`s_refine_list[]`) and recomputed cooperatively across full 32-thread warps in **exact IEEE-754 FP64 (`--fmad=false`)**, guaranteeing **100% bit-exact `BLAKE3` parity** with stock CPU `worldgen.generate_chunk_full`.

## Empirical Perlin3D Error Probe (`131,072` points, up to `±10,000,000` coords)

| Speculative Tier | Representation | Empirical Max Error vs FP64 | Certified Bound (`±ε`) | Status |
|---|---|---:|---:|---|
| **`FP32`** | IEEE-754 `float` (24-bit mantissa) | `1.82e-6` | `2.00e-5` | PASS |
| **`INT16 (Q15)`** | Signed 15-bit fixed-point integer | `2.25e-3` | `3.00e-3` | PASS |
| **`FP16 (__half2)`** | Native CUDA 2-wide `__half2` SIMD | `7.98e-3` | `2.00e-2` | PASS |
| **`INT8 (Q7)`** | Signed 7-bit fixed-point integer | `4.62e-2` | `1.00e-1` | PASS |
| **`FP8 (e4m3)`** | Native CUDA 12 `__nv_fp8_e4m3` (3-bit mantissa) | `1.83e-1` | `3.50e-1` | PASS |

## 4-Dimension Verified Shootout (RTX 4070 Ti `sm_89` + Ryzen 9 9900X `.Half` 12T)

Measured on **1,024 chunks (`32×32`) × 3 rounds** per tier per dimension, 2-stream ragged `u8` pipeline, CPU finish capped at `.Half` (12/24 threads), via `./tools/run-speculative-bench.sh` using the four dimension configs in `mods/chunk_turbo_lib/dimensions.blood`.
Every speculative tier achieved **`32/32` near-spawn AND `16/16` far (`x = ±1,000,000`) `BLAKE3` exact parity** across all four dimensions (**`960/960`** verified chunks).

### 1/4 Overworld `H=384` (`-64..320`, open sky + deepslate + water + caves)

| Mode | GPU Kernel (µs/ch) | Kernel Speedup | Full E2E (µs/ch) | E2E Throughput | `BLAKE3` Near / Far (`±1M`) | Accept (Dens / Carve) |
|---|---:|---:|---:|---:|---|---:|
| **Exact FP64 (baseline)** | `11.83 µs` | `1.00×` | `16.40 µs` | `60,975 ch/s` | `32/32` · `16/16` | N/A |
| **Spec `FP32 → FP64`** | `7.15 µs` | `1.65×` | `12.04 µs` | `83,062 ch/s` | **`32/32` · `16/16`** | `61.2%` / `21.3%` |
| **Spec `INT16 (Q15) → FP64`** | **`6.78 µs`** | **`1.74×`** | `11.19 µs` | `89,352 ch/s` | **`32/32` · `16/16`** | `61.0%` / `20.5%` |
| **Spec `FP16 (__half2) → FP64`** | `7.13 µs` | `1.66×` | **`10.84 µs`** | **`92,265 ch/s`** | **`32/32` · `16/16`** | `60.0%` / `15.5%` |
| **Spec `INT8 (Q7) → FP64`** | `7.11 µs` | `1.66×` | `11.48 µs` | `87,080 ch/s` | **`32/32` · `16/16`** | `55.3%` / `0.3%` |
| **Spec `FP8 (e4m3) → FP64`** | `9.18 µs` | `1.29×` | `13.96 µs` | `71,649 ch/s` | **`32/32` · `16/16`** | `40.9%` / `0.0%` |
| *Raw Fast FP32 (approx ref)* | *`3.77 µs`* | *`3.14×`* | *`6.96 µs`* | *`143,641 ch/s`* | *`27/32` · **`0/16`*** | *N/A* |

### 2/4 Nether `H=128` (`0..128`, bedrock roof + floor, lava sea `Y=31`, ceiling `StoneDepth { below: true }`)

| Mode | GPU Kernel (µs/ch) | Kernel Speedup | Full E2E (µs/ch) | E2E Throughput | `BLAKE3` Near / Far (`±1M`) | Accept (Dens / Carve) |
|---|---:|---:|---:|---:|---|---:|
| **Exact FP64 (baseline)** | `24.88 µs` | `1.00×` | `33.15 µs` | `30,170 ch/s` | `32/32` · `16/16` | N/A |
| **Spec `FP32 → FP64`** | `12.61 µs` | `1.97×` | `19.73 µs` | `50,693 ch/s` | **`32/32` · `16/16`** | `55.3%` / `29.5%` |
| **Spec `INT16 (Q15) → FP64`** | **`12.17 µs`** | **`2.04×`** | **`18.49 µs`** | **`54,082 ch/s`** | **`32/32` · `16/16`** | `54.3%` / `28.5%` |
| **Spec `FP16 (__half2) → FP64`** | `12.82 µs` | `1.94×` | `18.50 µs` | `54,051 ch/s` | **`32/32` · `16/16`** | `48.9%` / `22.9%` |
| **Spec `INT8 (Q7) → FP64`** | `15.03 µs` | `1.65×` | `20.95 µs` | `47,724 ch/s` | **`32/32` · `16/16`** | `28.7%` / `5.1%` |
| **Spec `FP8 (e4m3) → FP64`** | `20.19 µs` | `1.23×` | `25.77 µs` | `38,803 ch/s` | **`32/32` · `16/16`** | `2.3%` / `0.0%` |
| *Raw Fast FP32 (approx ref)* | *`7.86 µs`* | *`3.17×`* | *`11.37 µs`* | *`87,942 ch/s`* | *`31/32` · **`0/16`*** | *N/A* |

### 3/4 The End `H=256` (`0..256`, dry void + sparse floating islands, no caves)

| Mode | GPU Kernel (µs/ch) | Kernel Speedup | Full E2E (µs/ch) | E2E Throughput | `BLAKE3` Near / Far (`±1M`) | Accept (Dens / Carve) |
|---|---:|---:|---:|---:|---|---:|
| **Exact FP64 (baseline)** | `5.92 µs` | `1.00×` | `9.25 µs` | `108,133 ch/s` | `32/32` · `16/16` | N/A |
| **Spec `FP32 → FP64`** | **`1.73 µs`** | **`3.42×`** | `5.26 µs` | `190,253 ch/s` | **`32/32` · `16/16`** | `77.5%` / `100.0%` |
| **Spec `INT16 (Q15) → FP64`** | `1.77 µs` | `3.34×` | **`5.19 µs`** | **`192,786 ch/s`** | **`32/32` · `16/16`** | `77.2%` / `100.0%` |
| **Spec `FP16 (__half2) → FP64`** | `1.79 µs` | `3.30×` | `5.70 µs` | `175,521 ch/s` | **`32/32` · `16/16`** | `75.6%` / `100.0%` |
| **Spec `INT8 (Q7) → FP64`** | `1.84 µs` | `3.21×` | `5.83 µs` | `171,539 ch/s` | **`32/32` · `16/16`** | `68.3%` / `100.0%` |
| **Spec `FP8 (e4m3) → FP64`** | `3.29 µs` | `1.80×` | `6.25 µs` | `160,034 ch/s` | **`32/32` · `16/16`** | `41.9%` / `100.0%` |
| *Raw Fast FP32 (approx ref)* | *`2.11 µs`* | *`2.81×`* | *`5.77 µs`* | *`173,338 ch/s`* | *`31/32` · **`9/16`*** | *N/A* |

### 4/4 Overworld Caves `H=384` (`-64..320`, `has_ceiling: true`, full-height multi-cavern worst case)

| Mode | GPU Kernel (µs/ch) | Kernel Speedup | Full E2E (µs/ch) | E2E Throughput | `BLAKE3` Near / Far (`±1M`) | Accept (Dens / Carve) |
|---|---:|---:|---:|---:|---|---:|
| **Exact FP64 (baseline)** | `62.39 µs` | `1.00×` | `78.13 µs` | `12,798 ch/s` | `32/32` · `16/16` | N/A |
| **Spec `FP32 → FP64`** | **`37.70 µs`** | **`1.65×`** | **`52.66 µs`** | **`18,990 ch/s`** | **`32/32` · `16/16`** | `47.5%` / `25.4%` |
| **Spec `INT16 (Q15) → FP64`** | `40.01 µs` | `1.56×` | `55.93 µs` | `17,878 ch/s` | **`32/32` · `16/16`** | `46.2%` / `24.4%` |
| **Spec `FP16 (__half2) → FP64`** | `41.32 µs` | `1.51×` | `54.88 µs` | `18,222 ch/s` | **`32/32` · `16/16`** | `38.7%` / `19.0%` |
| **Spec `INT8 (Q7) → FP64`** | `49.22 µs` | `1.27×` | `58.23 µs` | `17,172 ch/s` | **`32/32` · `16/16`** | `14.6%` / `1.7%` |
| **Spec `FP8 (e4m3) → FP64`** | `65.56 µs` | `0.95×` | `73.77 µs` | `13,555 ch/s` | **`32/32` · `16/16`** | `0.0%` / `0.0%` |
| *Raw Fast FP32 (approx ref)* | *`22.17 µs`* | *`2.81×`* | *`30.93 µs`* | *`32,332 ch/s`* | ***`19/32`** · **`0/16`*** | *N/A* |

## Key Findings Across All Four Dimensions

- **The End (`H=256`): Certified Speculative FP32/INT16 beats even *non-exact* Raw Fast FP32!** Because the speculative kernel runs 8 slabs in parallel (225 threads/wave) and early-accepts `77.5%` of density and `100%` of carve with zero FP64 work, `Spec FP32 → FP64` (`1.73 µs`, `3.42×`) and `Spec INT16 → FP64` (`1.77 µs`, `192.8k ch/s` E2E) are both faster than `Raw Fast FP32` (`2.11 µs`, `173.3k ch/s`) while staying **100% bit-exact**.
- **Nether (`H=128`) & Overworld Caves (`H=384`): Solid `1.65×–2.04×` bit-exact kernel speedup even with zero open sky!** `Spec FP32 → FP64` and `Spec INT16 (Q15) → FP64` remain resilient (`46%–55%` density accept, `24%–30%` carve accept) even under full bedrock ceiling+floor 3D caverns where `Raw Fast FP32` fails `13/32` chunks near spawn (`19/32`) and `16/16` chunks at `±1M`.
- **Precision floor proven on dense 3D caverns:** `FP8 (e4m3)` drops to `2.3%` density accept in the Nether and **`0.0%`** in `Overworld Caves` (running slower than baseline Exact FP64 at `0.95×`), confirming `FP32` / `INT16 (Q15)` / `FP16 (__half2)` as the true sweet spot.

## Running the 4-Dimension Suite

```bash
./tools/verify-all.sh
./tools/run-speculative-bench.sh
```
