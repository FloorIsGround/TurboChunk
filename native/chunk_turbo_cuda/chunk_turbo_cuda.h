#ifndef CHUNK_TURBO_CUDA_H
#define CHUNK_TURBO_CUDA_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Limits matching Marrow SDK `noise` and `worldgen` packages.
#define CT_MAX_OCTAVES          16
#define CT_MAX_NOISES           16
#define CT_MAX_DENSITY_NODES    256
#define CT_MAX_SPLINES          16
#define CT_MAX_SPLINE_KNOTS     32
#define CT_MAX_BIOME_TARGETS    64
#define CT_MAX_SURFACE_RULES    128
#define CT_MAX_SURFACE_ROOTS    32

// Execution modes for `ct_cuda_generate_batch`.
#define CT_CUDA_MODE_EXACT_F64          0
#define CT_CUDA_MODE_FAST_F32           1
#define CT_CUDA_MODE_EXACT_F64_GPU_ONLY 2
#define CT_CUDA_MODE_FAST_F32_GPU_ONLY  3
// Certified speculative mixed-precision -> Exact IEEE-754 FP64 refinement modes
// (all guarantee 100% bit-exact BLAKE3 parity with stock CPU & Exact FP64!):
#define CT_CUDA_MODE_SPEC_FP32          4
#define CT_CUDA_MODE_SPEC_INT16         5
#define CT_CUDA_MODE_SPEC_FP16          6
#define CT_CUDA_MODE_SPEC_INT8          7
#define CT_CUDA_MODE_SPEC_FP8           8
#define CT_CUDA_MODE_SPEC_FP32_GPU_ONLY  9
#define CT_CUDA_MODE_SPEC_INT16_GPU_ONLY 10
#define CT_CUDA_MODE_SPEC_FP16_GPU_ONLY  11
#define CT_CUDA_MODE_SPEC_INT8_GPU_ONLY  12
#define CT_CUDA_MODE_SPEC_FP8_GPU_ONLY   13

typedef struct CtSpecStats {
    uint64_t density_spec_total;
    uint64_t density_fp64_refined;
    uint64_t carve_spec_total;
    uint64_t carve_fp64_refined;
} CtSpecStats;

// DensityOp tags matching `noise.DensityOp`.
#define CT_DOP_CONST        0
#define CT_DOP_ADD          1
#define CT_DOP_MUL          2
#define CT_DOP_MIN          3
#define CT_DOP_MAX          4
#define CT_DOP_CLAMP        5
#define CT_DOP_ABS          6
#define CT_DOP_SQUEEZE      7
#define CT_DOP_SQUARE       8
#define CT_DOP_CUBE         9
#define CT_DOP_HALF_NEG     10
#define CT_DOP_QUARTER_NEG  11
#define CT_DOP_Y_GRAD       12
#define CT_DOP_NOISE2D      13
#define CT_DOP_NOISE3D      14
#define CT_DOP_SHIFT_A      15
#define CT_DOP_SHIFT_B      16
#define CT_DOP_SPLINE       17
#define CT_DOP_INTERPOLATE  18

// SurfaceRule tags matching `noise.SurfaceRule`.
#define CT_SR_STATE           0
#define CT_SR_ABOVE_Y         1
#define CT_SR_BELOW_Y         2
#define CT_SR_BIOME_IS        3
#define CT_SR_STONE_DEPTH     4
#define CT_SR_NOISE_THRESHOLD 5

// YAnchor tags matching `noise.YAnchor`.
#define CT_YANCHOR_ABSOLUTE 0
#define CT_YANCHOR_SURFACE  1
#define CT_YANCHOR_WATER    2

#define CT_NO_NODE 0xFFFFFFFFu

typedef struct CtPerlinDesc {
    uint8_t perm512[512];
    double xo;
    double yo;
    double zo;
    int32_t offsets_2d_finite;
    int32_t offsets_3d_finite;
} CtPerlinDesc;

typedef struct CtOctaveEntryDesc {
    CtPerlinDesc perlin;
    double freq;
    double weight;
    double amp;
} CtOctaveEntryDesc;

typedef struct CtNormalNoiseDesc {
    double value_factor;
    double max_value;
    int32_t first_count;
    int32_t second_count;
    CtOctaveEntryDesc first[CT_MAX_OCTAVES];
    CtOctaveEntryDesc second[CT_MAX_OCTAVES];
} CtNormalNoiseDesc;

typedef struct CtDensityNodeDesc {
    uint32_t op;
    uint32_t a;
    uint32_t b;
    uint32_t c;
    uint32_t aux;
    uint8_t dep;
    uint8_t pad[3];
    double p0;
    double p1;
    double p2;
    double p3;
    double const_val;
} CtDensityNodeDesc;

typedef struct CtSplineKnotDesc {
    double loc;
    double val;
    double deriv;
} CtSplineKnotDesc;

typedef struct CtSplineDesc {
    uint32_t count;
    uint32_t pad;
    double min_bound;
    double max_bound;
    CtSplineKnotDesc knots[CT_MAX_SPLINE_KNOTS];
} CtSplineDesc;

typedef struct CtBiomeTargetDesc {
    int32_t temp_min, temp_max;
    int32_t humid_min, humid_max;
    int32_t cont_min, cont_max;
    int32_t erosion_min, erosion_max;
    int32_t depth_min, depth_max;
    int32_t weird_min, weird_max;
    int32_t offset;
    uint16_t biome_id;
    uint16_t pad;
} CtBiomeTargetDesc;

typedef struct CtSurfaceRuleDesc {
    uint32_t tag;
    int32_t i_param;   // offset, max_depth, or biome_id
    uint32_t u_param;  // anchor, below (0/1), or state_id
    uint32_t then_rule;
    double min_noise;
    double max_noise;
} CtSurfaceRuleDesc;

typedef struct CtGenConfigDesc {
    int32_t min_y;
    int32_t height;
    int32_t sea_level;
    uint32_t stone_state;
    uint32_t deepslate_state;
    uint32_t water_state;
    uint32_t bedrock_state;
    uint32_t air_state;
    double cave_thresh;

    uint32_t density_valid;
    uint32_t density_root;
    uint32_t node_count;
    uint32_t noise_count;
    uint32_t spline_count;
    uint32_t xz_op_count;
    uint32_t y_op_count;
    uint32_t xyz_op_count;

    uint32_t biome_target_count;
    uint16_t default_biome;
    uint8_t biomes_depth_invariant;
    uint8_t needs_depth_below;
    uint8_t needs_surface_noise;
    uint8_t has_depth_cap;
    uint8_t pad0[2];
    int32_t max_depth_above;

    uint32_t surface_rule_count;
    uint32_t surface_root_count;

    uint32_t compact_palette_len;
    uint32_t pad1;
    uint32_t compact_palette[256];

    CtDensityNodeDesc nodes[CT_MAX_DENSITY_NODES];
    uint32_t xz_ops[CT_MAX_DENSITY_NODES];
    uint32_t y_ops[CT_MAX_DENSITY_NODES];
    uint32_t xyz_ops[CT_MAX_DENSITY_NODES];
    CtNormalNoiseDesc noises[CT_MAX_NOISES];
    CtNormalNoiseDesc cave_noise;
    CtSplineDesc splines[CT_MAX_SPLINES];
    CtBiomeTargetDesc biome_targets[CT_MAX_BIOME_TARGETS];
    CtSurfaceRuleDesc surface_rules[CT_MAX_SURFACE_RULES];
    uint32_t surface_roots[CT_MAX_SURFACE_ROOTS];
} CtGenConfigDesc;

// Returns 1 if a usable CUDA GPU is available, 0 otherwise.
int32_t ct_cuda_available(void);

// Writes GPU device name (NUL-terminated), SM count, and VRAM in MiB. Returns 1 on success.
int32_t ct_cuda_device_info(uint8_t* name_buf, size_t name_cap, int32_t* out_sm_count, int32_t* out_vram_mb);

// Uploads a compiled GenConfig to GPU memory and returns an opaque handle (> 0), or 0 on failure.
uint64_t ct_cuda_config_create(const CtGenConfigDesc* cfg, uint32_t max_batch_chunks);

// ABI version handshake checked atomically by `cuda_loader.c` before publishing symbols.
#define CT_CUDA_ABI_VERSION 4

// Number of concurrent double-buffered CUDA stream/staging slots per `CtCudaContext`.
#define CT_CUDA_PIPELINE_SLOTS 2

// Returns the compiled C/CUDA ABI version (`CT_CUDA_ABI_VERSION`).
int32_t ct_cuda_abi_version(void);

// Releases all GPU and pinned host resources associated with `handle`.
void ct_cuda_config_destroy(uint64_t handle);

// Executes Noise + Biomes + Surface + Carve for `count` chunks on GPU.
// `coords_xz` contains `count * 2` int32s: [cx0, cz0, cx1, cz1, ...].
// `out_voxels` (optional when GPU_ONLY mode) receives `count * 256 * height` uint32s (bounded by `out_voxels_len`).
// `out_biomes` (optional when GPU_ONLY mode) receives `count * 16 * ((height+3)/4)` uint16s (bounded by `out_biomes_len`).
// `out_max_ne` (optional) receives `count` int32s of highest non-empty relative Y per chunk (bounded by `out_max_ne_len`).
// Returns 0 on success, negative error code on failure.
int32_t ct_cuda_generate_batch(
    uint64_t handle,
    int32_t mode,
    uint64_t seed,
    const int32_t* coords_xz,
    uint32_t count,
    uint32_t* out_voxels,
    size_t out_voxels_len,
    uint16_t* out_biomes,
    size_t out_biomes_len,
    int32_t* out_max_ne,
    size_t out_max_ne_len
);

// Compact palette-packed & height-trimmed GPU generation!
// Packs voxels [0..batch_max_layers) as 1-byte palette indices (12x-16x less PCIe D2H!),
// writing tightly packed `u8` directly into `out_voxels_u8` (or keeping in pinned memory if NULL).
// Writes `*out_packed_layers` = number of Y layers packed per chunk (`0..height`).
// Returns 0 on success, negative error code on failure.
int32_t ct_cuda_generate_batch_compact(
    uint64_t handle,
    int32_t mode,
    uint64_t seed,
    const int32_t* coords_xz,
    uint32_t count,
    uint8_t* out_voxels_u8,
    uint16_t* out_biomes,
    int32_t* out_max_ne,
    int32_t* out_packed_layers
);

// Unpacks one chunk `chunk_idx` directly from the context's pinned GPU staging buffers
// into `dst_voxels[0..dst_voxels_len]` and `dst_biomes[0..dst_biomes_len]` (safe to call
// from multiple CPU worker threads concurrently for distinct `chunk_idx`!).
// Validates buffer lengths before writing and fills skipped layers `[packed_layers..prev_dirty_layers)`
// with the configured `air_state` (using fast zero-fill only when `air_state == 0`).
int32_t ct_cuda_unpack_pinned_chunk(
    uint64_t handle,
    uint32_t chunk_idx,
    uint32_t packed_layers,
    uint32_t prev_dirty_layers,
    uint32_t* dst_voxels,
    size_t dst_voxels_len,
    uint16_t* dst_biomes,
    size_t dst_biomes_len,
    int32_t* out_max_ne
);

// Non-blocking submit of a per-chunk ragged-packed GPU terrain batch on pipeline `slot`
// (`0 <= slot < CT_CUDA_PIPELINE_SLOTS`). Each chunk packs ONLY its own `[0..max_ne[i]+1)`
// active layers into a prefix-summed u8 stream (zero wasted PCIe sky bytes across mixed biomes).
// Returns 0 immediately after queueing work on `slot`'s CUDA stream, or negative error code.
int32_t ct_cuda_submit_batch_ragged(
    uint64_t handle,
    uint32_t slot,
    int32_t mode,
    uint64_t seed,
    const int32_t* coords_xz,
    uint32_t count
);

// Completes metadata sync and ragged u8 PCIe D2H for a batch previously submitted to `slot`.
// Writes total transferred ragged voxel bytes to `*out_total_packed_bytes` (optional).
// Returns 0 on success, negative error code on failure.
int32_t ct_cuda_finish_batch_ragged(
    uint64_t handle,
    uint32_t slot,
    uint64_t* out_total_packed_bytes
);

// Unpacks one chunk `chunk_idx` from pipeline `slot`'s ragged pinned staging buffers using
// that chunk's exact per-chunk layer count and byte offset (thread-safe across distinct `chunk_idx`).
int32_t ct_cuda_unpack_pinned_chunk_slot(
    uint64_t handle,
    uint32_t slot,
    uint32_t chunk_idx,
    uint32_t prev_dirty_layers,
    uint32_t* dst_voxels,
    size_t dst_voxels_len,
    uint16_t* dst_biomes,
    size_t dst_biomes_len,
    int32_t* out_max_ne
);

// Returns speculative acceptance / FP64 refinement telemetry from the last batch on `slot`.
int32_t ct_cuda_get_spec_stats(
    uint64_t handle,
    uint32_t slot,
    CtSpecStats* out_stats
);

// Empirical GPU probe over 131,072 random 3D points measuring max(|perlin_f64 - perlin_spec|)
// for all 5 speculative tiers [FP32, INT16, FP16, INT8, FP8] to certify error bounds on-device.
int32_t ct_cuda_probe_spec_errors(
    uint64_t handle,
    double out_max_err[5],
    double out_cert_bound[5]
);

#ifdef __cplusplus
}
#endif

#endif // CHUNK_TURBO_CUDA_H
