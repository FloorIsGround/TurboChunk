#ifndef CHUNK_TURBO_VULKAN_H
#define CHUNK_TURBO_VULKAN_H

#include "../chunk_turbo_cuda/chunk_turbo_cuda.h"
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ABI version handshake for `libchunk_turbo_vulkan.so`.
#define CT_VK_ABI_VERSION 1

// Execution modes for Vulkan Compute (both guarantee 100% bit-exact IEEE-754 FP64 BLAKE3 parity!).
#define CT_VK_MODE_EXACT_F64  0
#define CT_VK_MODE_SPEC_FP32  1

// Explicit std430-safe flat descriptor structs (zero uint8/uint16 padding ambiguity).
typedef struct CtVkPerlinDesc {
    double xo;
    double yo;
    double zo;
    uint32_t offsets_2d_finite;
    uint32_t offsets_3d_finite;
    uint32_t perm512[512]; // 1 uint per entry for fast direct GLSL indexing
} CtVkPerlinDesc;

typedef struct CtVkOctaveDesc {
    double freq;
    double weight;
    double amp;
    uint32_t pad0;
    uint32_t pad1;
    CtVkPerlinDesc perlin;
} CtVkOctaveDesc;

typedef struct CtVkNormalNoiseDesc {
    double value_factor;
    int32_t first_count;
    int32_t second_count;
    CtVkOctaveDesc first[CT_MAX_OCTAVES];
    CtVkOctaveDesc second[CT_MAX_OCTAVES];
} CtVkNormalNoiseDesc;

typedef struct CtVkSplineKnotDesc {
    double loc;
    double val;
    double deriv;
    double pad;
} CtVkSplineKnotDesc;

typedef struct CtVkSplineDesc {
    uint32_t count;
    uint32_t pad;
    CtVkSplineKnotDesc knots[CT_MAX_SPLINE_KNOTS];
} CtVkSplineDesc;

typedef struct CtVkDensityNodeDesc {
    uint32_t op;
    uint32_t a;
    uint32_t b;
    uint32_t c;
    uint32_t aux;
    uint32_t dep;
    double p0;
    double p1;
    double p2;
    double p3;
    double const_val;
    double op_lo;
    double op_hi;
    double pad;
} CtVkDensityNodeDesc;

typedef struct CtVkBiomeTargetDesc {
    int32_t temp_min, temp_max;
    int32_t humid_min, humid_max;
    int32_t cont_min, cont_max;
    int32_t erosion_min, erosion_max;
    int32_t depth_min, depth_max;
    int32_t weird_min, weird_max;
    int64_t offset_sq;
    uint32_t biome_id;
    uint32_t pad;
} CtVkBiomeTargetDesc;

typedef struct CtVkSurfaceRuleDesc {
    uint32_t kind;
    int32_t i_param;
    uint32_t u_param;
    uint32_t then_rule;
    double min_noise;
    double max_noise;
} CtVkSurfaceRuleDesc;

typedef struct CtVkConfigBuf {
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
    uint32_t default_biome;
    uint32_t biomes_depth_invariant;
    uint32_t needs_depth_below;
    uint32_t needs_surface_noise;
    uint32_t has_depth_cap;
    int32_t max_depth_above;
    uint32_t surface_rule_count;

    uint32_t surface_root_count;
    uint32_t compact_palette_len;
    uint32_t compact_palette[256];

    CtVkDensityNodeDesc nodes[CT_MAX_DENSITY_NODES];
    uint32_t xz_ops[CT_MAX_DENSITY_NODES];
    uint32_t y_ops[CT_MAX_DENSITY_NODES];
    uint32_t xyz_ops[CT_MAX_DENSITY_NODES];
    CtVkNormalNoiseDesc noises[CT_MAX_NOISES];
    CtVkNormalNoiseDesc cave_noise;
    CtVkSplineDesc splines[CT_MAX_SPLINES];
    CtVkBiomeTargetDesc biome_targets[CT_MAX_BIOME_TARGETS];
    CtVkSurfaceRuleDesc surface_rules[CT_MAX_SURFACE_RULES];
    uint32_t surface_roots[CT_MAX_SURFACE_ROOTS];
} CtVkConfigBuf;

int32_t ct_vk_abi_version(void);
int32_t ct_vk_available(void);
int32_t ct_vk_device_info(
    uint8_t* name_buf,
    size_t name_cap,
    uint32_t* out_vendor_id,
    uint32_t* out_device_type,
    int32_t* out_vram_mb,
    int32_t* out_has_f64
);

uint64_t ct_vk_config_create(const CtGenConfigDesc* cfg, uint32_t max_batch_chunks);
void ct_vk_config_destroy(uint64_t handle);

int32_t ct_vk_generate_batch_compact(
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

int32_t ct_vk_unpack_pinned_chunk(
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

int32_t ct_vk_get_spec_stats(uint64_t handle, CtSpecStats* out_stats);

#ifdef __cplusplus
}
#endif

#endif // CHUNK_TURBO_VULKAN_H
