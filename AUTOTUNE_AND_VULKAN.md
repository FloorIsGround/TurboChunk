# Branch: Hardware Auto-Tuner, Winning Speculative Tiers & Cross-Vendor Vulkan Compute

> **Branch:** `feat/autotune-and-vulkan-gpu` (branched off `main` with the 4-dimension test suite; `main` remains untouched)

This branch promotes the **3 winning bit-exact speculative CUDA tiers** (`Spec FP32`, `Spec INT16 Q15`, `Spec FP16 __half2` — dropping the `INT8`/`FP8` dead weight and removing the CUDA-12-only `cuda_fp8.h` requirement), adds a **portable cross-vendor Vulkan 1.2 Compute backend** (`libchunk_turbo_vulkan.so`), and introduces a **self-verifying Startup Hardware Auto-Tuner** (`HybridContext.autotune` + `Backend.AutoTune`).

## 1. Self-Verifying Startup Hardware Auto-Tuner (`HybridContext.autotune`)

When a server boots (or initializes a dimension), calling `ctx.autotune(seed, probe_chunks)` automatically discovers and benchmarks every available bit-exact backend on the host (`CpuMulti`, `CudaExactF64`, `CudaSpecFp32`, `CudaSpecInt16`, `CudaSpecFp16`, `VulkanExactF64`, `VulkanSpecFp32`) under the active `ThreadBudget` (default `.Half`):

1. **Mandatory Live `BLAKE3` Canary Gate (Near + `±1,000,000` Blocks):** Every candidate must match stock CPU `worldgen.generate_chunk_full` bit-for-bit on `8/8` canary chunks (4 near spawn + 4 at `cx, cz = ±62,500`). Any driver bug or FP64 FMA contraction mismatch immediately disqualifies that candidate (`AutoTuneStatus.DisqualifiedMismatch`) so corrupt chunks can never be emitted.
2. **Per-Dimension E2E Micro-Benchmark:** Each verified candidate runs a warm-up + timed equal-population E2E batch (`128` chunks) and the fastest verified winner is cached on `HybridContext` for `.AutoTune` dispatch.
3. **Smart iGPU Protection:** If a machine only has a weak integrated GPU (like a 2-CU Ryzen Raphael iGPU) that is slower than multi-core CPU SIMD, the auto-tuner verifies it cleanly and still picks `CPU Multi-Core` automatically.

## 2. Cross-Vendor Vulkan 1.2 Compute (`native/chunk_turbo_vulkan/`)

- **Single portable GLSL 460 compute shader** (`chunk_turbo_terrain.comp`) compiled to SPIR-V and embedded directly inside `libchunk_turbo_vulkan.so` (`237 KiB`), dynamically loading `libvulkan.so.1` via `dlopen` (zero link-time Vulkan dependency on headless servers).
- **Two specialized pipelines (`SPEC_MODE` specialization constant):**
  - `VulkanExactF64`: exact IEEE-754 FP64 (`precise` / SPIR-V `OpDecorate NoContraction`).
  - `VulkanSpecFp32`: exact FP64 coordinate range-reduction + 8-slab parallel FP32 interval speculation + cooperative `precise` FP64 boundary refinement (**`1.44×–5.05×` faster than `VulkanExactF64`** with `100%` bit-exact `BLAKE3`!).
- **Device selection:** `CHUNK_TURBO_VULKAN_DEVICE=auto|nvidia|amd|intel|cpu|<substring>|<index>`, `CHUNK_TURBO_DISABLE_VULKAN=1`, `CHUNK_TURBO_VULKAN_LIB=/path/to/libchunk_turbo_vulkan.so`.

## 3. Verified 4-Profile × 4-Dimension Results (`./tools/run-autotune-bench.sh`)

Measured on **AMD Ryzen 9 9900X** (`.Half` = 12/24T) + **NVIDIA GeForce RTX 4070 Ti** + **AMD RDNA2 iGPU (`RADV RAPHAEL_MENDOCINO`, Mesa 25.2.8)**, `128`-chunk equal-population probe per dimension. Every verified entry passed **`8/8` near + `±1,000,000` `BLAKE3` parity**:

| Dimension | Profile 1: Full Host (CUDA + Vulkan + CPU) | Profile 2: Non-CUDA Vulkan (RTX 4070 Ti) | Profile 3: Real AMD RDNA2 (`RADV` 2-CU iGPU) | Profile 4: CPU-Only (`.Half` 12T) |
|---|---|---|---|---|
| **1/4 Overworld `H=384`** | **CUDA Spec INT16** `10.63 µs` (`94.1k/s`) | **CPU Multi** `20.70 µs` *(Vk Spec: `41.19 µs`, `2.66×` vs Vk F64)* | **CPU Multi** `21.17 µs` *(AMD Vk Spec: `451.9 µs`, **`2.29×`** vs AMD F64, `8/8` exact!)* | **CPU Multi** `20.16 µs` (`49.6k/s`) |
| **2/4 Nether `H=128`** | **CUDA Spec INT16** `19.30 µs` (`51.8k/s`) | **Vulkan Spec FP32** `58.77 µs` *(beats 12T CPU `65.52 µs`!)* | **CPU Multi** `62.20 µs` *(AMD Vk Spec: `539.8 µs`, **`1.54×`** vs AMD F64, `8/8` exact!)* | **CPU Multi** `67.69 µs` (`14.8k/s`) |
| **3/4 The End `H=256`** | **CUDA Spec FP16** `5.98 µs` (`167.2k/s`) | **CPU Multi** `15.89 µs` *(Vk Spec: `18.66 µs`, **`5.53×`** vs Vk F64!)* | **CPU Multi** `16.25 µs` *(AMD Vk Spec: `213.4 µs`, **`3.64×`** vs AMD F64, `8/8` exact!)* | **CPU Multi** `15.99 µs` (`62.5k/s`) |
| **4/4 Overworld Caves `H=384`** | **CUDA Spec INT16** `62.78 µs` (`15.9k/s`) | **Vulkan Spec FP32** `91.40 µs` *(**`1.89×`** faster than 12T CPU `172.8 µs`!)* | **CPU Multi** `176.56 µs` *(AMD Vk Spec: `1679 µs`, **`1.44×`** vs AMD F64, `8/8` exact!)* | **CPU Multi** `173.88 µs` (`5.8k/s`) |

## Usage

```bash
./tools/verify-all.sh
./tools/run-autotune-bench.sh
```
