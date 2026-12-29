# TurboChunk — Parallel CPU & CUDA Chunk Generation Accelerator for Marrow (Blood)

*(Marrow mod ID: `chunk-turbo`, library ID: `chunk-turbo-lib`)*

A modular, deterministic chunk-generation acceleration library, live Minecraft `26.4.1` Marrow `v0.3.23` mod (`parallel_terrain: true`, lock-free `on_chunk_noise_worker` & `on_chunk_noise_biomes_worker`), and optional CUDA GPU backend for [Marrow](https://github.com/MarrowMC/marrow) (targeting Marrow SDK `^0.3.23`, Blood `0.0.26`, MC `26.4.1`).

## Scope & Architecture

ChunkTurbo provides two complementary acceleration tiers cleanly separated across three modules:

1. **`mods/chunk_turbo_lib/` (`chunk-turbo-lib`, Marrow `Library`, `caps: []`)**
   - Pure-Blood, sandbox-clean (`marrow check --sandbox`: 0 violations), zero steady-state heap allocations (`@budget(max_heap_allocs: 0)` verified in tests across both vanilla End and full modded/aquifer/carver dimensions).
   - **Live Minecraft `26.4.1` Dynamic Datapack Worldgen Compiler (`mc264_json.blood`, `mc264_registry.blood`, `mc264_rng.blood`, `mc264_noise.blood`, `mc264_biomes.blood`, `mc264_carver.blood`, `mc264_overworld.blood`, `mc264_worldgen.blood`)**: Compiles live server `NoiseGeneratorSettings`, `BiomeSource`, `MaterialRule`, `MaterialCondition`, `WorldCarver`, and `worldgen/noise` + `worldgen/density_function` datapack JSONs (loaded generically via Marrow `v0.3.17` `Data.dimension_worldgen_json` + `Data.list_data_resources`/`Data.read_data_resource`) into a bit-exact FP32/FP64 evaluator matching `minecraft-26.4.1-client.jar` instruction-for-instruction across **all 33 `DensityFunction` opcodes** (including `CubicSpline`, `RangeChoice`, `IntervalSelect`, `FindTopSurface`, `Shift/ShiftA/ShiftB`, `Cache`, `Upscale`, `BlendedNoise`, `EndIslandFunction`), **MultiNoise `Climate$RTree` + Voronoi `BiomeManager`**, **`CaveWorldCarver` + `CanyonWorldCarver`**, **`NoiseBasedAquifer`**, **`OreVeinRule`**, **`BandlandsRule`**, and **`SurfaceExtensions`** (`eroded_badlands` pillars & `frozen_ocean`/`deep_frozen_ocean` icebergs).
   - **Marrow SDK `worldgen` Accelerator (`compiled_graph.blood`, `fast_noise.blood`, `pipeline_fast.blood`, `batch_scheduler.blood`, `multi_player.blood`)**: Drop-in bit-exact (`BLAKE3`-identical) stages for Marrow's native Blood `worldgen.GenConfig` pipeline, multi-core & shared-border strip schedulers, and a Vessel-complementary multi-player fair compute batch planner (`plan_multiplayer_dispatch`).
2. **`mods/chunk_turbo_mod/` (`chunk-turbo` `0.3.0`, Marrow `Mod`, `parallel_terrain: true`)**
   - Hooks `.Init`, `.Shutdown`, `.WorldLoad`, `.ServerTick`, **lock-free parallel `.ChunkNoiseBiomes` (`on_chunk_noise_biomes_worker`, `ChunkStatus.NOISE_BIOMES`)**, **lock-free parallel `.ChunkNoise` (`on_chunk_noise_worker`, `ChunkStatus.TERRAIN`)**, and `.ChunkGen`, running concurrently across up to **32 chunkgen worker threads** with zero `g_mrt_lock` contention (and automatically handling Marrow's serialized mixed-pack fallback slot `32`).
   - **Immutable Plan Publishing + Shared Per-Worker Scratch (`marrow.terrain_plan_publish` / `terrain_plan_acquire` / `terrain_scratch_*`)**: On `.WorldLoad` (and automatically on live `/reload` via `Data.data_revision()` in `.ServerTick`, plus lazy discovery of brand-new modded dimensions in `.ChunkGen`), compiles each supported dimension's live `NoiseGeneratorSettings` + `BiomeSource` + `MaterialRule` + carvers + aquifers + `worldgen/structure/*.json` + full `WorldRead.world_info(dim)` height bounds (`-64..320` Overworld, `0..256` Nether/End, with datapack `dimension_type/*.json` fallback) into an immutable `PublishedTerrainPlan` shared across all workers via `std.sync.Shared`. On startup `rev=0 -> rev=1`, exact input verification retags unchanged plans in place instead of recompiling all dimensions a second time. Each worker leases a single persistent, dimension-sized `TerrainWorkerScratch` (`3.47 MB` Overworld, `137 KB` Nether, `3.4 KB` End) shared across both `NOISE_BIOMES` and `TERRAIN` (pre-warming `64×64` quart-biome and 2D climate caches with zero steady-state heap allocations), commits quart biomes in **1 zero-alloc, zero-copy `submit_chunk_biome_batch` FFM call** (`ChunkBiomeBatch` with 16-byte uniform section records, handing off cleanly to vanilla / `CompactChunkBiomeResolver` Voronoi zoom), and commits all non-air terrain sections in **1 zero-alloc, zero-copy `submit_chunk_section_batch` FFM call** (`ChunkSectionBatch` with 12-byte `O(1)` uniform `SingleValuePalette` records and single end-of-batch `SEC_FLAG_PRIME_HEIGHTMAPS_NOW`).
   - **Default `managed_dims = "auto"` (all vanilla & modded noise dimensions, fail-closed)**:
     - **Accelerated live out-of-the-box:** **Overworld (`dim 0`)**, **The Nether (`dim -1`)**, **The End (`dim 1`)**, and **arbitrary modded/datapack noise-based dimensions** built from standard MC `26.4.1` JSON worldgen registries.
     - **Data-driven `TerrainAdjustment.NONE` beardifier filter (fail-closed):** Reads live `worldgen/structure/*.json` to identify structures whose `"terrain_adaptation"` is `"none"` (23/52 vanilla structures including `mineshaft`, `ruined_portal`, `ocean_ruin_*`, `shipwreck`, `monument`, `fortress`, `bastion_remnant`, and `end_city`). Chunks referencing ONLY `TerrainAdjustment.NONE` structures stay on the fast Blood parallel worker path (matching vanilla `Beardifier.forStructuresInChunk` -> `Beardifier.EMPTY`), while chunks referencing any beardifier (`beard_thin`/`beard_box`/`bury`/`encapsulate`) or unknown structure fall back cleanly to vanilla `ChunkGenerator.buildTerrain`.
     - **Fail-closed safety:** Non-noise generators (e.g., Superflat/Debug) or modded dimensions using unrecognized custom Java `DensityFunction`/carver codecs publish no plan (`DIM_MODE_PASSTHROUGH`) so vanilla runs untouched.
   - Also provides off-thread live `Mc264CompiledDim` `on_terrain_preview` (`MTS1` v1 coarse LOD grids via `mc264_sample_fast_column` + `MCS1` v1 chunk previews, registered on all active dimensions via `"CTB2"` `Core.terrain_preview_config(PREVIEW_CFG_FLAG_REPLACE_DIM, ...)` with live `minecraft:worldgen/biome` registry IDs and zero duplicate plan memory), optional explicit demo dimension support (e.g. `managed_dims = "auto,2641"`), and the `chunk_turbo.gen.v1` IPC service.
3. **`native/chunk_turbo_cuda/` + `native/chunk_turbo_gpu/`**
   - Optional CUDA GPU backend (`libchunk_turbo_cuda.so`) loaded dynamically via a thread-safe `dlopen` shim (`cuda_loader.c`) with automatic runtime GPU detection and explicit backend reporting (`BatchRunResult`).
   - `.Auto` falls back cleanly to multi-core CPU (`actual_backend: .CpuMulti`) when no CUDA GPU is available; explicit `.CudaExactF64` / `.CudaFastF32` requests never silently fall back to CPU and return a non-zero `error_code` if CUDA is unavailable or fails.

## Verified Live Minecraft `26.4.1` Parity & Performance

### Live Multi-Threaded Minecraft `26.4.1` Server Verification & Benchmark (`Marrow v0.3.20`, `parallel_terrain: true`)

Measured on a real headless Minecraft `26.4.1` `DedicatedServer` (**AMD Ryzen 9 9900X**, 24 threads, OpenJDK `25.0.5.1`, MC `Util.backgroundExecutor()` 23-worker `ForkJoinPool`, seed `42`, default `managed_dims = "auto"`), **3 strictly interleaved Vanilla vs. TurboChunk rounds** in fresh JVMs and fresh worlds (`BIOMES` pre-populated with a 2-chunk halo before timing `TERRAIN`):

| Live Multi-Threaded MC `26.4.1` Workload (3 interleaved rounds, `0` voxel + `0` heightmap diffs) | Vanilla MC `26.4.1` (median / range) | TurboChunk `0.3.0` (`Marrow v0.3.20` `parallel_terrain`) | Throughput (Vanilla → TurboChunk) | Median Speedup |
|---|---:|---:|---:|---:|
| **Overworld `TERRAIN` (`dim 0`, `16×16 = 256` ch, `25.17M` voxels)** | `1,482.00 ms` (`1414.9–1492.1`) | **`778.66 ms`** (`740.0–793.6`) | `173 ch/s` → **`329 ch/s`** | **`1.90×`** (`-47.5%`) |
| **The Nether `TERRAIN` (`dim -1`, `12×12 = 144` ch, `4.72M` voxels)** | `324.91 ms` (`316.7–342.1`) | **`192.05 ms`** (`189.3–192.2`) | `443 ch/s` → **`750 ch/s`** | **`1.69×`** (`-40.9%`) |
| **The End `TERRAIN` (`dim 1`, `12×12 = 144` ch, `4.72M` voxels)** | `100.28 ms` (`99.9–109.5`) | **`69.10 ms`** (`68.7–73.3`) | `1,436 ch/s` → **`2,084 ch/s`** | **`1.45×`** (`-31.1%`) |
| **Live Server Tick MSPT during burst (median / peak)** | `7.10 ms` / `52.72 ms` | **`4.41 ms`** / **`49.26 ms`** | No `g_mrt_lock` tick stalls | Lower avg & peak MSPT |

- **Bit-exact multi-threaded voxel + heightmap parity:** **544 / 544 chunks (`34,603,008 / 34,603,008` voxels + all primed `Heightmap.Types`, `0` diffs)** across Overworld (`256` chunks, including `TerrainAdjustment.NONE` mineshafts/ruined portals/shipwrecks/ocean ruins), The Nether (`144` chunks), and The End (`144` chunks, including empty outer void chunks).
- **Dynamic datapack registry & startup plan reuse:** Loaded `noises=65`, `dfs=55`, `rules=44`, `conds=8`, `biomes=68`, `carvers=4`, `non_beardifier_structs=23` live on `.WorldLoad` (`rev=0`), verified unchanged inputs on `rev=0 -> rev=1` to retag all 3 compiled plans in place (skipping duplicate startup recompile), and recompiles cleanly on any live `/reload` modification.
- **Per-worker scratch footprint:** Dimension-sized exact-capacity worker caches cut per-worker heap scratch by **`24.6%`** in Overworld (`4.60 MB → 3.47 MB`), **`88.5%`** in Nether (`1.19 MB → 137 KB`), and **`33.6%`** in End (`5.1 KB → 3.4 KB`), saving **`36+ MB`** across 32 concurrent workers with zero steady-state heap allocations.
- **Full 4-Accelerator Stacking (`Marrow v0.3.23` + Blood `0.0.26`, PRs `#2235`, `#2240`, `#2242`, `#2244`, `#2245`, `#2252`, `#2254`, `#2269`):** Verified **0 voxel + 0 biome + 0 heightmap diffs across all 544 chunks (`34,603,008` voxels)** on official Marrow `v0.3.23` + Blood `0.0.26` (both standalone and full 4-accelerator stack). On an idle Ryzen 9 9900X (3 interleaved rounds × 4 arms, MC `26.4.1`, seed `42`, `git-8391aaed4b` with `#2252`/`#2254`), stacking **TurboChunk (zero-copy `submit_chunk_section_batch` + `submit_chunk_biome_batch` + `WorldRead.world_info` + quarter-wave `Mth.SIN` LUT + `@overflow(wrap)` hot loops)** with **`-Dmarrow.accel.worldgen=true -Dmarrow.accel.light=true -Dmarrow.accel.features=true -Dmarrow.accel.features.parallel=true`** cut Java `Climate$RTree` searches from `2.73M → 513K` (zero Java `NOISE_BIOMES` across Overworld/Nether/End), cut Overworld `TERRAIN` by **`-27.6%`** (`873.50 → 632.44 ms`) and Nether `TERRAIN` by **`-23.5%`** (`225.26 → 172.27 ms`) relative to the prior `write_chunk_sections_batch` copy path, and delivered:
  - **Overworld `TERRAIN` (`256` ch):** Vanilla `1,556.80 ms` (`1446–1937`) → TurboChunk standalone **`632.44 ms`** (`570.9–768.7`, **`2.46×`**) → **`TurboChunk + Full Stack` `618.98 ms`** (`570.1–955.4`, **`2.52×`** / **`-60.2%`**).
  - **The Nether `TERRAIN` (`144` ch):** Vanilla `366.25 ms` (`365–386`) → TurboChunk standalone **`172.27 ms`** (`163.0–176.2`, **`2.13×`** / **`-53.0%`**; stacked `177.15 ms` = **`2.07×`**).
  - **The End `TERRAIN` (`144` ch):** Vanilla `113.75 ms` (`103–125`) → TurboChunk standalone **`66.37 ms`** (`64.6–66.4`, **`1.71×`**) → **`TurboChunk + Full Stack` `63.05 ms`** (`57.9–97.5`, **`1.80×`** / **`-44.6%`**).
  - **Overworld `BIOMES` (`256` ch):** Vanilla `632.95 ms` (`518–725`) → TurboChunk standalone **`475.15 ms`** (`451–488`, **`1.33×`**) → **`TurboChunk + Full Stack` `435.36 ms`** (`410.9–493.1`, **`1.45×`** / **`-31.2%`**).
  - **Overworld `EMPTY → FULL` (`256` ch):** Vanilla `746.56 ms` (`741–835`) → **`TurboChunk + Full Stack` `561.95 ms`** (`526.5–648.0`, **`1.33×`** / **`-24.7%`**).
  - **The Nether `EMPTY → FULL` (`144` ch):** Vanilla `237.20 ms` (`211–345`) → **`TurboChunk + Full Stack` `189.07 ms`** (`186.8–190.4`, **`1.25×`** / **`-20.3%`**).
- **Cross-OS & Cross-Hardware Fleet Verification (`marrow git-8391aaed4b` / `0.3.22`, `blood 0.0.25`, MC `26.4.1`):** Verified **6/6 PASS** (`server` + `fuzz`, full 4-accelerator stack) live across **Linux `x86-64-v3`** (Ryzen 9 9900X, `13.69s`), **Linux `x86-64-v2`** (Ivy Bridge Xeon E5-2660 v2 with `BLOOD_CPU=x86-64-v2` + `-Dmarrow.isa.allow_legacy=true`, zero `SIGILL`, `65.28s` on HDD / down to `43.11s` warm), and **Windows 11 Pro `x86-64-v3`** (Ryzen 5 5600X, native LLVM 20 + MSVC `.clot` build, `19.62s`), all confirming `noise_biomes=true` on all 3 dimensions (`dim 0`, `dim -1`, `dim 1`), `dim_y=-64..320` / `0..256` via `WorldRead.world_info`, `data_revision 0->1 unchanged: reused 3 compiled terrain plans`, and zero traps.
- **Direct `NoiseBasedChunkGenerator.buildTerrain` Bit-Exact Oracle Parity (`0` diffs across all 3 dimensions):**
  - **Overworld (`dim 0`):** **300/300 chunks (`29,491,200 / 29,491,200` voxels, `0` diffs)** across `31` unique Overworld blocks (`100/100` contiguous `10×10`, `100/100` isolated stride-32 wide-world sample, and `100/100` special-biome suite).
  - **The Nether (`dim -1`):** **100/100 chunks (`3,276,800 / 3,276,800` voxels, `0` diffs)** across all 5 Nether biomes including far `|x| >= 704` coordinates.
  - **The End (`dim 1`):** **100/100 chunks (`3,276,800 / 3,276,800` voxels, `0` diffs)** + **973/973** full Anvil `.mca` End chunks (**31,883,264/31,883,264** blocks, `0` diffs).

### Live MC `26.4.1` `ChunkStatus.TERRAIN` Benchmark (1T, Vanilla Java `26.4.1` vs. ChunkTurbo Blood)

Measured on **AMD Ryzen 9 9900X** (Linux x86-64), OpenJDK `25.0.5.1` (HotSpot C2 JIT warmed with 2 full 100-chunk passes before each trial) vs. Blood `0.0.25` (`--release`, fresh scratch per trial with cold cross-chunk caches), **5 strictly interleaved A/B pairs** per workload on identical **100-chunk** grids with **0/100 mismatched chunks** verified on every single trial:

| Dimension (`100` MC `26.4.1` chunks, 1 thread, `0` voxel diffs) | Vanilla Java `26.4.1` (`buildTerrain` only) | ChunkTurbo Blood (`--release`) | Per Chunk (Java → Blood) | Median Speedup |
|---|---:|---:|---:|---:|
| **Overworld (`dim 0`, `H=384`, contiguous `10×10` exploration)** | `686.15 ms` (`663.02–717.54`) | **`235.02 ms`** (`231.74–242.19`) | `6.86 ms` → **`2.35 ms`** | **`2.92×`** |
| **Overworld (`dim 0`, `H=384`, isolated stride-32 cold-cache, 30 blocks)** | `605.20 ms` (`600.48–609.76`) | **`249.09 ms`** (`247.77–251.55`) | `6.05 ms` → **`2.49 ms`** | **`2.43×`** |
| **The Nether (`dim -1`, `H=128`, 5 biomes + `\|x\|≥704`)** | `213.21 ms` (`210.67–216.64`) | **`59.78 ms`** (`59.06–60.46`) | `2.13 ms` → **`0.60 ms`** | **`3.57×`** |
| **The End (`dim 1`, `H=128`, 25 main + 75 outer islands)** | `154.31 ms` (`151.35–156.51`) | **`7.97 ms`** (`7.90–8.34`) | `1.54 ms` → **`0.08 ms`** | **`19.36×`** |

*Scope & methodology notes: (1) Java timings measure `NoiseBasedChunkGenerator.buildTerrain` ONLY (with `createNoiseBiomes` + `createBiomes` pre-populated outside the timer), whereas ChunkTurbo's Overworld & Nether timings include its internal `6×6×qny` quart-biome grid + Voronoi zoom, making the Java baseline strictly conservative. (2) Contiguous `10×10` Overworld benefits from ChunkTurbo's `64×64` cross-chunk coarse-column and quart-biome border caches (zero steady-state allocations, invalidated automatically on dimension/seed change), while the isolated stride-32 row measures `0%` cross-chunk border-cache hits across a `5,120×5,120`-block region spanning 30 block types. (3) On The End, `19.36×` reflects the 25-main / 75-outer island workload where chunk-batched `EndIslandFunction` and interval bounds skip empty void cells; on an earlier denser 400-chunk isolated End kernel workload, median speedup was `2.47×` (`75.23 ms` vs `30.41 ms`). (4) End-to-end live server chunk generation also includes `BIOMES` (`0.70 ms/ch` = `0.25 ms` `NOISE_BIOMES` + `0.45 ms` `BIOMES_ZOOM`), `FEATURES` (`2.62 ms/ch`, spread across 12+ feature classes with `9,283` `getBlockState`, `862` `getBiome`, and `404` `setBlock` calls/ch), Marrow section FFI writes, lighting, and region I/O.*

## Verified Marrow SDK & CUDA Benchmarks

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
  - **28 unit/integration tests** (`19` in `chunk_turbo_lib` + `9` in `chunk_turbo_mod`, all passing in `./tools/verify-all.sh` on Marrow `v0.3.23` + Blood `0.0.26`) plus CUDA regression checks in `bench/hybrid_bench` and `bench/multiplayer_bench` covering live MC `26.4.1` JSON compilation across vanilla & synthetic custom modded/datapack dimensions (`mymod:crystal_realm` with splines, aquifers, cave+canyon carvers, ore veins, bandlands, 3D noise thresholds, `@budget(max_heap_allocs: 0)` steady-state chunk gen and `mc264_sample_fast_column` `MTS1` sampling), live `"CTB2"` `Core.terrain_preview_config` + `MTS1`/`MCS1` `on_terrain_preview` with live `minecraft:worldgen/biome` registry ID mapping, 1-ULP & `Mth.getSeed` 32-bit wrap parity, `McNoiseCol3d` bit-exactness, datapack-wrapped `minecraft:end/islands` caching, chunk-batched `EndIslandFunction` & column-batched `BlendedNoise` exactness, `auto` multi-dimension SimHost routing, all-air section skipping + void-chunk heightmap priming, uniform section packing, startup `rev=0 -> rev=1` plan reuse & `/reload` invalidation, `beardifier` fail-closed guards, dynamic `ThreadBudget` policies (`.Half`/`.Full`/`.Fraction`/`.Fixed`/`.AdaptiveMspt`), multi-player DRR fairness/dedup/eviction, non-zero `air_state`, floating-point `Interpolate` cancellation, saturated & manually populated non-finite splines, high/low/high strip borders, ores replacing air at `BelowTop(0)`, `StoneDepth { below: true }` (FP64 & FP32), extreme `i32` spiral coordinates, 2D Perlin `NaN` `yo`, lossless `>64`-state section palettes, full `MTS1`/`MCS1` record & section decoding, and strict CUDA error reporting.
- **CUDA Fast F32 (E2E)** *(experimental)*: **`99.9994%–99.9999%`** exact **pre-decoration terrain** (`stage_noise + stage_surface + stage_carve`) voxel agreement against stock CPU across 32 verified chunks per preset (`Overworld H=128`: `99.9994%`, `Overworld H=384`: `99.9997%`, `Floating Isles H=128`: `99.9999%`).
- **Hardware & descriptor limits**:
  - On consumer Ada Lovelace GPUs (`RTX 4070 Ti`, 1:64 FP64:FP32 throughput ratio), `CUDA Exact F64` matches or slightly outperforms a 24-thread Ryzen 9 9900X on `1,024`-chunk batches while offloading terrain compute from CPU cores, whereas `CUDA Fast F32` utilizes full-rate FP32 throughput.
  - The GPU descriptor supports up to `256` density nodes, `16` normal noises, `16` cubic splines (up to `32` knots each), `64` biome targets, `128` surface rules, `32` surface roots, and `256` compact palette states; configs exceeding these bounds fall back cleanly to CPU in `.Auto` mode or return an explicit error for explicit CUDA requests.
- **Benchmark scope**: These numbers measure Marrow's native Blood `worldgen` pipeline on the SDK demo presets (`preset_overworld_demo` at `H=128`/`H=384` and `preset_floating_isles_demo`), not full vanilla Minecraft `26.4.1` worldgen (which includes structures, multi-chunk feature passes, lighting, and disk I/O).

## Key Optimizations

- **Live MC `26.4.1` Dynamic Worldgen Engine (`mc264_worldgen.blood`, `mc264_noise.blood`, `mc264_overworld.blood`)**:
  - **Cross-Chunk `64×64` Shared Coarse-Column & Quart-Biome Border Caches**: Reuses boundary coarse density pillars (`main` + `noodle_toggle`) and `6×6×qny` quart-biome columns across contiguous `16×16`-chunk windows (`dim_cache_epoch`-stamped, zero steady-state heap allocations).
  - **16-Octave Y-Cell-Cached `McNoiseCol3d` + Compile-Time `BlendedNoise` Y-Bound Trimming**: Hoists X/Z math once per column AND caches per-octave integer `yi` permutation/gradient taps across consecutive Y steps (100% IEEE-754 bit-identical), while proving exact Y-slide bounds to skip `BlendedNoise` on trimmed top/bottom density layers.
  - **Flat Interior `MaterialRule` Analyzer (`InteriorGuard`, `UgBiomeBand`, `low_band` Gradient)**: Accelerates ~90% of solid voxels (including `deepslate` + its `y=1..7` transition gradient and 3D-noise cave biomes like `ice_caves`/`sulfur_caves` with 4-Y uniform-8-corner biome skip) in a flat non-recursive loop.
  - **Tight One-Sided `ore_vein` Toggle + Convex-Hull `ore_vein_a`/`b` Cell Pruning**: Proves one-sided dead bands (`toggle < 0.4` for copper, `toggle > -0.4` for iron) plus exact 8-corner convex-hull pruning on `ore_vein_a`/`b` (`|v| > 0.08`) into a per-`4×8×4`-cell active table, cutting per-voxel ore-vein DF evaluations by `~8.6×`, alongside cached aquifer X/Z squared distances (`aq_xz_d2`), integer `d2 - d1 >= 25` aquifer boundary early exits, and lazy noodle-ridge corner evaluation.
  - **64 KB Quarter-Wave `Mth.SIN` LUT + Carver Occupancy Mask & Bounding-Circle Reject**: Shares one immutable 16,385-entry quarter-wave sine LUT on `Mc264CompiledDim` (bit-exact across all 65,536 indices, cutting carvers by **`-51.7%`** Overworld / **`-46.7%`** Nether), pairs it with a 256-bit per-column `Mc264CarvingMask.col_mask` and geometric bounding-circle reject, splits `mc264_fill_surface_columns` with Z-row cache locality + contiguous interior run fills + 4-slot 3D noise pool + `@overflow(wrap)` hot loops, and streams terrain via single-pass `pack_chunk_sections_into_batch` with `dirty_max_y` sky-section tracking into Marrow's zero-alloc, zero-copy `TerrainWorker.submit_chunk_section_batch` / `submit_chunk_biome_batch` ([MarrowMC/marrow#2252](https://github.com/MarrowMC/marrow/pull/2252) + `#2254`).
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
# 1. Run full Marrow v0.3.23 + Blood 0.0.26 verification (DAG, --sandbox, pack, 28 unit/SimHost/
#    SimTerrainWorker/MTS1/MCS1/IPC tests, strict-wiring, release .clot fuse, inspect, and 40-run fuzz)
./tools/verify-all.sh

# 2. Fuse a release .clot for Minecraft 26.4.1 (Marrow 0.3.23)
marrow fuse ./mods --mc 26.4.1 --compile --release -o ./chunk-turbo.clot

# 3. Build CUDA library (optional; requires nvcc + NVIDIA GPU, sm_50+, defaults to sm_89)
CUDA_ARCH=sm_89 ./native/chunk_turbo_cuda/build.sh

# 4. Run equal-population CPU + CUDA interleaved benchmarks & CPU-only fallback check
VERIFY_CPU_FALLBACK=1 ./tools/run-benchmarks.sh
```

To point the Blood FFI loader at a custom library path or force CPU-only execution:

- `CHUNK_TURBO_CUDA_LIB=/path/to/libchunk_turbo_cuda.so` — explicit path to the compiled CUDA shared library.
- `CHUNK_TURBO_DISABLE_CUDA=1` — disables CUDA loading and forces CPU fallback.

## Server & Cross-Hardware Deployment Notes

- **Pair with Marrow's Host Accelerators (recommended on Marrow `v0.3.23+`):**
  - Pass `-Dmarrow.accel.worldgen=true -Dmarrow.accel.light=true -Dmarrow.accel.features=true -Dmarrow.accel.features.parallel=true` to the server JVM (or client JVM for singleplayer) so Marrow's `CompactChunkBiomeResolver`, flat SoA `Climate$RTree`, threaded `LightAccel`, and hardened `R=2` parallel `FeatureAccel` stack cleanly alongside TurboChunk's parallel `.ChunkNoiseBiomes` and `.ChunkNoise` workers. Add `-Dmarrow.accel.stats=true` for shutdown counters.
- **HDD-backed servers (`sync-chunk-writes=false`):**
  - TurboChunk runs purely in memory during `ChunkStatus.NOISE_BIOMES` and `ChunkStatus.TERRAIN` and can generate burst chunks (`forceload`, fast elytra flight, pregen) faster than a spinning HDD can sequentially `fsync()` each region write when Minecraft's default `sync-chunk-writes=true` is enabled — which can cause multi-minute `Saving chunks` stalls on shutdown. On HDD-backed servers, set `sync-chunk-writes=false` in `server.properties` (and consider `-Dmarrow.accel.storage=true`).
- **Pre-AVX2 x86-64 CPUs (`x86-64-v2` vs `x86-64-v3`):**
  - Blood `0.0.25` defaults to `x86-64-v3` (AVX2/BMI1/BMI2 — Haswell / Zen+ or newer). On older pre-AVX2 CPUs (e.g., Ivy Bridge Xeons), compile with `BLOOD_CPU=x86-64-v2` and pass `-Dmarrow.isa.allow_legacy=true` on Marrow `v0.3.23+` (added via [MarrowMC/marrow#2226](https://github.com/MarrowMC/marrow/issues/2226) / `#2229`).
- **Section & Noise-Biome Batch Streaming:**
  - Wired onto Marrow's zero-alloc, zero-copy `TerrainWorker.submit_chunk_section_batch` (`O(1)` uniform-section fast path, [MarrowMC/marrow#2231](https://github.com/MarrowMC/marrow/issues/2231) / `#2235` / `#2252` / `#2254`) and parallel `HOOK_CHUNK_NOISE_BIOMES` + `submit_chunk_biome_batch` (`#2245` / `#2254`), reading live `dimension_type` height bounds via `WorldRead.world_info(dim)`.

## License

MIT — see [LICENSE](LICENSE).
