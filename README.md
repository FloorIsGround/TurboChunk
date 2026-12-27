# ChunkTurbo — CPU & CUDA Chunk Generation Accelerator for Marrow (Blood)

A modular, deterministic chunk-generation acceleration library, reference Marrow mod, and optional CUDA GPU backend for [Marrow](https://github.com/MarrowMC/marrow) (targeting Marrow SDK `0.3.11`, Blood `0.0.22`, MC `26.4.1`).

## Scope & Architecture

ChunkTurbo accelerates Marrow's native Blood `worldgen` pipeline (`stage_noise` → biomes → `stage_surface` → `stage_carve` → `stage_decorate` → `recompute_heightmaps`) across three cleanly separated layers:

1. **`mods/chunk_turbo_lib/` (`chunk-turbo-lib`, Marrow `Library`, `caps: []`)**
   - Pure-Blood, sandbox-clean (`marrow check --sandbox`: 0 violations), zero steady-state heap allocations (`@budget(max_heap_allocs: 0)` verified on the core generation entrypoints), designed as a bit-exact (`BLAKE3`-identical) drop-in accelerator for supported Marrow `worldgen.GenConfig` pipelines (see Parity & Accuracy below for verified coverage).
   - Drop-in accelerated stages (`generate_chunk_fast`, `stage_noise_fast`, `stage_surface_fast`, `stage_carve_fast`, `stage_decorate_fast`, `recompute_heightmaps_fast`), multi-core & shared-border strip schedulers (`generate_batch_par`, `generate_region_cpu_strip`, `generate_region_par`), and a **Vessel-complementary multi-player fair compute batch planner** (`plan_multiplayer_dispatch` in `multi_player.blood` — cross-player dedup, stale eviction, velocity lookahead, Deficit Round-Robin fairness, and urgent-CPU vs. bulk micro-batch routing, intentionally avoiding overlap with Vessel `c2me`'s `ChunkStatus` FSM, ticket levels, and halo lock table).
2. **`mods/chunk_turbo_mod/` (`chunk-turbo`, Marrow `Mod`)**
   - Reference Marrow SDK integration mod hooking `.Init`, `.Shutdown`, `.ServerTick`, `.ChunkGen`, `.ChunkDecorate` (`WorldWrite.write_chunk_sections` streaming all vertical sections with lossless up-to-4096-entry palettes), off-thread `on_terrain_preview` (validated `MTS1` v1 density/biome grids and full multi-section `MCS1` v1 block+biome snapshots), and the `chunk_turbo.gen.v1` IPC service.
   - **Important scope note:** This reference mod targets a managed demo dimension (`DEFAULT_MANAGED_DIM = 2641`) using `worldgen.preset_overworld_demo` (Marrow SDK demo block/biome state IDs). It does **not** directly replace live vanilla Minecraft `26.4.1` Overworld (`dim 0`) generation; doing so requires Marrow to wire `HOOK_CHUNK_NOISE` and bind live server registry block/biome state IDs into `GenConfig`.
3. **`native/chunk_turbo_cuda/` + `native/chunk_turbo_gpu/`**
   - Optional CUDA GPU backend (`libchunk_turbo_cuda.so`) loaded dynamically via a thread-safe `dlopen` shim (`cuda_loader.c`) with automatic runtime GPU detection and explicit backend reporting (`BatchRunResult`).
   - `.Auto` falls back cleanly to multi-core CPU (`actual_backend: .CpuMulti`) when no CUDA GPU is available; explicit `.CudaExactF64` / `.CudaFastF32` requests never silently fall back to CPU and return a non-zero `error_code` if CUDA is unavailable or fails.

## Verified Benchmarks

Measured on **AMD Ryzen 9 9900X** (12C/24T, AVX-512) + **NVIDIA GeForce RTX 4070 Ti** (60 SMs, 12 GiB VRAM, `sm_89`, CUDA 12.0), Blood `0.0.22` (`--opt 3 --lto thin`), Marrow SDK `0.3.11`.

All numbers below are from interleaved **equal-population** batches (**1,024 chunks (`32×32`) × 3 rounds = 3,072 chunk generations per backend**), consuming every chunk's full heightmap checksum into an opaque `black_box()` sink, via `VERIFY_CPU_FALLBACK=1 ./tools/run-benchmarks.sh`:

| Marrow SDK Preset (1,024 chunks × 3 rounds, equal population) | Stock 1T | Turbo CPU 1T | Turbo CPU 24T | CUDA Exact F64 (E2E) | CUDA Fast F32 (E2E) |
|---|---:|---:|---:|---:|---:|
| **Overworld Demo `H=128`** | 637.8 µs (`1,568/s`) | 110.6 µs (`9,039/s`, **5.76×**) | 12.34 µs (`81,058/s`, **51.7×**) | 9.07 µs (`110,222/s`, **70.3×**) | 4.50 µs (`222,214/s`, **141.7×**) |
| **Overworld `H=384` (`-64..320`)** | 1,732.4 µs (`577/s`) | 161.5 µs (`6,192/s`, **10.73×**) | 15.81 µs (`63,245/s`, **109.6×**) | 14.45 µs (`69,215/s`, **119.9×**) | 7.38 µs (`135,425/s`, **234.6×**) |
| **Floating Isles `H=128`** | 493.1 µs (`2,028/s`) | 182.7 µs (`5,473/s`, **2.70×**) | 16.98 µs (`58,902/s`, **29.0×**) | 16.09 µs (`62,134/s`, **30.6×**) | 6.50 µs (`153,816/s`, **75.8×**) |

### 16-Player Scattered-World Multi-Stream Benchmark (`Overworld H=384`)

Simulates **16 concurrent players** scattered across distant regions of an `H=384` Overworld (`4` fast elytra flyers enqueued first, `8` scattered/overlapping explorers, `4` stationary builders enqueued last, plus `16` stale teleported requests — `2,336` raw → `16` evicted, `77` deduped → `2,243` unique chunks, planner overhead `~182 µs`), via `bench/multiplayer_bench` in `./tools/run-benchmarks.sh`:

| Strategy (`2,243` unique `H=384` chunks across 16 scattered players) | Throughput | Builder Urgent / p50 / p99 Latency | PCIe D2H Voxels |
|---|---:|---:|---:|
| **Naive FIFO CPU (`.Full` 24T)** *(no fairness)* | `12.98 µs/chunk` (`77,063/s`) | — / `28.10 ms` / `29.11 ms` | N/A |
| **Fair DRR + Urgent CPU (`.Half` 12T — server default)** | `21.31 µs/chunk` (`46,917/s`) | **`3.13 ms`** / **`8.62 ms`** / **`16.76 ms`** | N/A |
| **Fair DRR + Urgent CPU (`.Full` 24T — pre-gen)** | `13.06 µs/chunk` (`76,596/s`) | **`2.32 ms`** / **`5.49 ms`** / **`10.27 ms`** | N/A |
| **Single-Stream Uniform-Trim CUDA F64** | `22.16 µs/chunk` (`45,131/s`) | — | `75.45 MiB` |
| **2-Stream Ragged CUDA Exact F64 (`.Half` 12T)** *(bit-exact)* | **`14.36 µs/chunk`** (`69,623/s`) | **`2.93 ms`** / **`7.68 ms`** / **`13.04 ms`** | **`67.07 MiB`** (`-11.1%` vs uniform, `11.7×` vs raw `u32`) |
| **2-Stream Ragged CUDA Fast F32 (`.Half` 12T)** *(experimental)* | **`6.14 µs/chunk`** (`162,959/s`) | **`2.92 ms`** urgent | **`67.07 MiB`** |

### Parity & Accuracy

- **Verified bit-exact `BLAKE3` parity against stock `worldgen.generate_chunk_full`:**
  - `Turbo CPU 24T` (`generate_batch_par`) and `CUDA Exact F64 (E2E)`: **32/32 chunks per preset** verified in `bench/hybrid_bench` across all three presets (`Overworld H=128`, `Overworld H=384`, `Floating Isles H=128`).
  - `2-Stream Ragged CUDA Exact F64` (`generate_batches_pipelined`): **32/32 scattered multi-player chunks** + non-zero `air_state = 42` (`8/8`) verified bit-exact `BLAKE3` in `bench/multiplayer_bench`.
  - `Turbo CPU 1T` (`generate_chunk_fast`), `Turbo Strip 1T` (`generate_region_cpu_strip`), and `Turbo RegPar` (`generate_region_par`): **16/16 chunks per preset** verified in `bench/cpu_bench` across all three presets.
  - **18 unit/integration tests** (`15` in `chunk_turbo_lib` + `3` in `chunk_turbo_mod`, all passing in `./tools/verify-all.sh`) plus CUDA regression checks in `bench/hybrid_bench` and `bench/multiplayer_bench` covering dynamic `ThreadBudget` policies (`.Half`/`.Full`/`.Fraction`/`.Fixed`/`.AdaptiveMspt`), multi-player DRR fairness/dedup/eviction, non-zero `air_state`, floating-point `Interpolate` cancellation, saturated & manually populated non-finite splines, high/low/high strip borders, ores replacing air at `BelowTop(0)`, `StoneDepth { below: true }` (FP64 & FP32), extreme `i32` spiral coordinates, 2D Perlin `NaN` `yo`, lossless `>64`-state section palettes, full `MTS1`/`MCS1` record & section decoding, and strict CUDA error reporting.
- **CUDA Fast F32 (E2E)** *(experimental)*: **`99.9994%–99.9999%`** exact **pre-decoration terrain** (`stage_noise + stage_surface + stage_carve`) voxel agreement against stock CPU across 32 verified chunks per preset (`Overworld H=128`: `99.9994%`, `Overworld H=384`: `99.9997%`, `Floating Isles H=128`: `99.9999%`).
- **Hardware & descriptor limits**:
  - On consumer Ada Lovelace GPUs (`RTX 4070 Ti`, 1:64 FP64:FP32 throughput ratio), `CUDA Exact F64` matches or slightly outperforms a 24-thread Ryzen 9 9900X on `1,024`-chunk batches while offloading terrain compute from CPU cores, whereas `CUDA Fast F32` utilizes full-rate FP32 throughput.
  - The GPU descriptor supports up to `256` density nodes, `16` normal noises, `16` cubic splines (up to `32` knots each), `64` biome targets, `128` surface rules, `32` surface roots, and `256` compact palette states; configs exceeding these bounds fall back cleanly to CPU in `.Auto` mode or return an explicit error for explicit CUDA requests.
- **Benchmark scope**: These numbers measure Marrow's native Blood `worldgen` pipeline on the SDK demo presets (`preset_overworld_demo` at `H=128`/`H=384` and `preset_floating_isles_demo`), not full vanilla Minecraft `26.4.1` worldgen (which includes structures, multi-chunk feature passes, lighting, and disk I/O).

## Key Optimizations

- **Static `DensityGraph` Compiler (`compiled_graph.blood`)**: Constant folding + coordinate-dependency tiering (`DEP_CONST`, `DEP_Y`, `DEP_XZ`, `DEP_XYZ`) hoisting 2D ops (`Noise2D`/`ShiftA`/`ShiftB`) out of the vertical slab loop (`33×` fewer 2D evaluations on `H=128`, `97×` fewer on `H=384`).
- **Conservative Interval-Arithmetic Y-Slab Culling**: Propagates sound `[min, max]` intervals through `DensityGraph` (with conservative fallbacks on non-passthrough `Interpolate`, large-magnitude cancellation, and non-finite knots) using `NormalNoise.max_value` to skip 3D density slab evaluation on guaranteed-solid or guaranteed-open vertical layers.
- **Branchless 4-Wide SIMD (`std.simd.f64x4`) Row-Invariant Perlin (`fast_noise.blood`)**: Duplicated `perm512` tables, branchless gradient dot products, hoisted Y/Z lattice math across 5-corner X rows, and exact IEEE-754 non-FMA arithmetic.
- **Sign-Homogeneous `4×4×4` Trilinear Fill & Solid-Floor Surface Jump (`pipeline_fast.blood`)**: Convex-combination 8-corner sign checks bypass per-voxel trilinear interpolation inside uniform cells; static `SurfaceRuleSet` analysis skips unused `depth_below` passes, unused `surf_noise`, and deep solid interior below `max_depth_above`; 16-wide Z-row sweeps improve cache locality.
- **Height-Culled Carver + Multi-Core & Shared-Border Region Scheduler (`batch_scheduler.blood`)**: Stops cave evaluation above `max_carvable_ry`, skips slabs whose corners fall below `cave_thresh`, caches shared chunk-border noise in strip regions, and scales across CPU threads via `std.tasks.PoolTasks`.
- **Fused CUDA GPU Kernels + Compact Palette-Packed Height-Trimmed PCIe D2H (`native/chunk_turbo_cuda/`)**:
  - **Exact FP64 (`--fmad=false`)**: 256-thread block-per-chunk coalesced Noise + Biomes + Surface + Carve with race-free two-phase carving in VRAM.
  - **Fast FP32 (`--use_fast_math`)**: Full-rate FP32 kernel including upward `StoneDepth { below: true }` support and race-free two-phase carving.
  - **Per-Chunk Ragged `u8` Packing + Double-Buffered Async Streams (CUDA ABI v3)**: Prefix-sums each chunk's individual active height `[0 .. max_ne[i]]` on GPU so mixed-elevation players sharing a batch transfer zero wasted sky bytes, while alternating across 2 non-blocking CUDA streams overlaps GPU terrain compute for Batch `k+1` with parallel CPU unpack/decorate/heightmaps for Batch `k`.
- **Dynamic `ThreadBudget` Concurrency Capping (`batch_scheduler.blood`, `HybridContext`)**: Enforces `.Half` (`max(1, width / 2)`, default on `HybridContext`), `.Full`, `.Fraction(num, den)`, `.Fixed(n)`, or `.AdaptiveMspt` (scales down to `width / 4` or `1` under high tick MSPT) dynamically per batch with zero thread-pool teardown, keeping 50% of host CPU threads free for live server ticks and I/O.
- **Multi-Player Fair Compute Batch Planner (`multi_player.blood`)**: Complements Vessel's `c2me` without duplicating `ChunkStatus` or halo locking — handles stale-ticket eviction, O(N) cross-player deduplication, velocity-predictive priority, Deficit Round-Robin fairness across players, and urgent-CPU vs. bulk-GPU lane splitting.

## Usage

```bash
# 1. Run full Marrow verification (DAG, --sandbox, pack, 18 unit/SimHost/MTS1/MCS1/IPC tests,
#    release .clot fuse, inspect, and 40-run black-box fuzz)
./tools/verify-all.sh

# 2. Build CUDA library (optional; requires nvcc + NVIDIA GPU, sm_50+, defaults to sm_89)
CUDA_ARCH=sm_89 ./native/chunk_turbo_cuda/build.sh

# 3. Run equal-population CPU + CUDA interleaved benchmarks & CPU-only fallback check
VERIFY_CPU_FALLBACK=1 ./tools/run-benchmarks.sh
```

To point the Blood FFI loader at a custom library path or force CPU-only execution:

- `CHUNK_TURBO_CUDA_LIB=/path/to/libchunk_turbo_cuda.so` — explicit path to the compiled CUDA shared library.
- `CHUNK_TURBO_DISABLE_CUDA=1` — disables CUDA loading and forces CPU fallback.

## License

MIT — see [LICENSE](LICENSE).
