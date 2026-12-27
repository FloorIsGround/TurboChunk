# ChunkTurbo — CPU & CUDA Chunk Generation Accelerator for Marrow (Blood)

A modular, deterministic chunk-generation acceleration library, reference Marrow mod, and optional CUDA GPU backend for [Marrow](https://github.com/MarrowMC/marrow) (targeting Marrow SDK `0.3.11`, Blood `0.0.22`, MC `26.4.1`).

## Scope & Architecture

ChunkTurbo accelerates Marrow's native Blood `worldgen` pipeline (`stage_noise` → biomes → `stage_surface` → `stage_carve` → `stage_decorate` → `recompute_heightmaps`) across three cleanly separated layers:

1. **`mods/chunk_turbo_lib/` (`chunk-turbo-lib`, Marrow `Library`, `caps: []`)**
   - Pure-Blood, sandbox-clean (`marrow check --sandbox`: 0 violations), zero steady-state heap allocations (`@budget(max_heap_allocs: 0)` verified on the core generation entrypoints), designed as a bit-exact (`BLAKE3`-identical) drop-in accelerator for supported Marrow `worldgen.GenConfig` pipelines (see Parity & Accuracy below for verified coverage).
   - Drop-in accelerated stages (`generate_chunk_fast`, `stage_noise_fast`, `stage_surface_fast`, `stage_carve_fast`, `stage_decorate_fast`, `recompute_heightmaps_fast`) plus multi-core (`generate_batch_par`) and shared-border strip (`generate_region_cpu_strip`, `generate_region_par`) schedulers.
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

### Parity & Accuracy

- **Verified bit-exact `BLAKE3` parity against stock `worldgen.generate_chunk_full`:**
  - `Turbo CPU 24T` (`generate_batch_par`) and `CUDA Exact F64 (E2E)`: **32/32 chunks per preset** verified in `bench/hybrid_bench` across all three presets (`Overworld H=128`, `Overworld H=384`, `Floating Isles H=128`).
  - `Turbo CPU 1T` (`generate_chunk_fast`), `Turbo Strip 1T` (`generate_region_cpu_strip`), and `Turbo RegPar` (`generate_region_par`): **16/16 chunks per preset** verified in `bench/cpu_bench` across all three presets.
  - **16 unit/integration tests** (`13` in `chunk_turbo_lib` + `3` in `chunk_turbo_mod`, all passing in `./tools/verify-all.sh`) plus CUDA regression checks in `bench/hybrid_bench` covering non-zero `air_state`, floating-point `Interpolate` cancellation, saturated & manually populated non-finite splines, high/low/high strip borders, ores replacing air at `BelowTop(0)`, `StoneDepth { below: true }` (FP64 & FP32), extreme `i32` spiral coordinates, 2D Perlin `NaN` `yo`, lossless `>64`-state section palettes, full `MTS1`/`MCS1` record & section decoding, and strict CUDA error reporting.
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
  - **Compact `u8` Palette Packing + Height Trimming + Parallel Pinned Unpack**: Packs active layers `[0 .. max_non_empty_ry]` into 1 byte/voxel before PCIe D2H (shrinking D2H traffic by ~4× from `u32`→`u8` plus ~3× from `H=384` empty-sky trimming, ~12× total on `H=384`) and unpacks directly into per-worker `ChunkWork` buffers across CPU threads.

## Usage

```bash
# 1. Run full Marrow verification (DAG, --sandbox, pack, 16 unit/SimHost/MTS1/MCS1/IPC tests,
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
