#include "chunk_turbo_cuda.h"
#include <cuda_runtime.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

extern "C" void ct_launch_exact_f64(
    const CtGenConfigDesc* d_cfg,
    uint64_t seed,
    const int32_t* d_coords_xz,
    uint32_t count,
    uint32_t* d_voxels,
    uint16_t* d_biomes,
    int32_t* d_max_ne,
    cudaStream_t stream
);

extern "C" void ct_launch_fast_f32(
    const CtGenConfigDesc* d_cfg,
    uint64_t seed,
    const int32_t* d_coords_xz,
    uint32_t count,
    uint32_t* d_voxels,
    uint16_t* d_biomes,
    int32_t* d_max_ne,
    cudaStream_t stream
);

extern "C" void ct_launch_speculative(
    int32_t spec_kind,
    const CtGenConfigDesc* d_cfg,
    uint64_t seed,
    const int32_t* d_coords_xz,
    uint32_t count,
    uint32_t* d_voxels,
    uint16_t* d_biomes,
    int32_t* d_max_ne,
    CtSpecStats* d_stats,
    cudaStream_t stream
);

extern "C" void ct_launch_probe_spec_errors(
    const CtGenConfigDesc* d_cfg,
    double* d_out_max_err,
    cudaStream_t stream
);

extern "C" void ct_get_cert_bounds(double out_bounds[5]);

static inline int32_t ct_mode_to_spec_kind(int32_t mode) {
    switch (mode) {
        case CT_CUDA_MODE_SPEC_FP32:  case CT_CUDA_MODE_SPEC_FP32_GPU_ONLY:  return 0;
        case CT_CUDA_MODE_SPEC_INT16: case CT_CUDA_MODE_SPEC_INT16_GPU_ONLY: return 1;
        case CT_CUDA_MODE_SPEC_FP16:  case CT_CUDA_MODE_SPEC_FP16_GPU_ONLY:  return 2;
        case CT_CUDA_MODE_SPEC_INT8:  case CT_CUDA_MODE_SPEC_INT8_GPU_ONLY:  return 3;
        case CT_CUDA_MODE_SPEC_FP8:   case CT_CUDA_MODE_SPEC_FP8_GPU_ONLY:   return 4;
        default: return -1;
    }
}

static inline bool ct_mode_is_gpu_only(int32_t mode) {
    return mode == CT_CUDA_MODE_EXACT_F64_GPU_ONLY
        || mode == CT_CUDA_MODE_FAST_F32_GPU_ONLY
        || (mode >= CT_CUDA_MODE_SPEC_FP32_GPU_ONLY && mode <= CT_CUDA_MODE_SPEC_FP8_GPU_ONLY);
}

typedef struct CtCudaSlot {
    int32_t* d_coords_xz;
    uint32_t* d_voxels;
    uint8_t* d_voxels_u8;
    uint16_t* d_biomes;
    int32_t* d_max_ne;
    int32_t* d_batch_max_ne;
    uint32_t* d_chunk_layers;
    uint64_t* d_chunk_offsets;
    uint64_t* d_total_packed_bytes;
    CtSpecStats* d_spec_stats;

    int32_t* h_coords_pinned;
    uint32_t* h_voxels_pinned;
    uint8_t* h_voxels_u8_pinned;
    uint16_t* h_biomes_pinned;
    int32_t* h_max_ne_pinned;
    int32_t* h_batch_max_ne_pinned;
    uint32_t* h_chunk_layers_pinned;
    uint64_t* h_chunk_offsets_pinned;
    uint64_t* h_total_packed_bytes_pinned;
    CtSpecStats* h_spec_stats_pinned;

    cudaStream_t stream;
    uint32_t active_count;
} CtCudaSlot;

typedef struct CtCudaContext {
    CtGenConfigDesc* d_cfg;
    CtGenConfigDesc h_cfg_copy;
    CtCudaSlot slots[CT_CUDA_PIPELINE_SLOTS];
    uint32_t max_batch;
    int32_t height;
    int32_t layers;
} CtCudaContext;

__global__ void k_reduce_batch_max_ne(const int32_t* __restrict__ max_ne, uint32_t count, int32_t* __restrict__ out_max) {
    __shared__ int32_t s_m[256];
    int32_t tid = threadIdx.x;
    int32_t m = -1;
    for (uint32_t i = (uint32_t)tid; i < count; i += 256u) {
        int32_t v = max_ne[i];
        if (v > m) m = v;
    }
    s_m[tid] = m;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_m[tid + stride] > s_m[tid]) s_m[tid] = s_m[tid + stride];
        __syncthreads();
    }
    if (tid == 0) *out_max = s_m[0];
}

__global__ void k_pack_voxels_u8(
    const CtGenConfigDesc* __restrict__ cfg,
    const uint32_t* __restrict__ d_voxels,
    const int32_t* __restrict__ d_batch_max_ne,
    uint32_t count,
    int32_t height,
    uint8_t* __restrict__ d_voxels_u8
) {
    uint32_t chunk_idx = blockIdx.x;
    if (chunk_idx >= count) return;
    int32_t max_ne = *d_batch_max_ne;
    int32_t packed_layers = (max_ne >= 0) ? (max_ne + 1) : 0;
    if (packed_layers > height) packed_layers = height;
    if (packed_layers <= 0) return;

    int32_t tid = threadIdx.x; // 0..255
    uint32_t pal_len = cfg->compact_palette_len;
    __shared__ uint32_t s_pal[256];
    if ((uint32_t)tid < pal_len) {
        s_pal[tid] = cfg->compact_palette[tid];
    }
    __syncthreads();

    const uint32_t* src = d_voxels + (size_t)chunk_idx * (size_t)(256 * height);
    uint8_t* dst = d_voxels_u8 + (size_t)chunk_idx * (size_t)(256 * packed_layers);

    for (int32_t ry = 0; ry < packed_layers; ++ry) {
        uint32_t st = src[ry * 256 + tid];
        uint8_t idx = 0u;
        if (st < pal_len && s_pal[st] == st) {
            idx = (uint8_t)st;
        } else {
            for (uint32_t p = 0; p < pal_len; ++p) {
                if (s_pal[p] == st) { idx = (uint8_t)p; break; }
            }
        }
        dst[ry * 256 + tid] = idx;
    }
}

// Builds per-chunk active layer counts and exact exclusive prefix-sum byte offsets on GPU.
// Eliminates cross-biome height-trim waste when mixed ocean + mountain players share a batch.
__global__ void k_build_ragged_offsets(
    const int32_t* __restrict__ d_max_ne,
    uint32_t count,
    int32_t height,
    uint32_t* __restrict__ d_chunk_layers,
    uint64_t* __restrict__ d_chunk_offsets,
    uint64_t* __restrict__ d_total_packed_bytes
) {
    uint64_t off = 0ULL;
    for (uint32_t i = 0; i < count; ++i) {
        int32_t m = d_max_ne[i];
        int32_t lay = (m >= 0) ? (m + 1) : 0;
        if (lay > height) lay = height;
        d_chunk_layers[i] = (uint32_t)lay;
        d_chunk_offsets[i] = off;
        off += (uint64_t)lay * 256ULL;
    }
    *d_total_packed_bytes = off;
}

__global__ void k_pack_voxels_u8_ragged(
    const CtGenConfigDesc* __restrict__ cfg,
    const uint32_t* __restrict__ d_voxels,
    const uint32_t* __restrict__ d_chunk_layers,
    const uint64_t* __restrict__ d_chunk_offsets,
    uint32_t count,
    int32_t height,
    uint8_t* __restrict__ d_voxels_u8
) {
    uint32_t chunk_idx = blockIdx.x;
    if (chunk_idx >= count) return;
    uint32_t packed_layers = d_chunk_layers[chunk_idx];
    if (packed_layers == 0u) return;

    int32_t tid = threadIdx.x; // 0..255
    uint32_t pal_len = cfg->compact_palette_len;
    __shared__ uint32_t s_pal[256];
    if ((uint32_t)tid < pal_len) {
        s_pal[tid] = cfg->compact_palette[tid];
    }
    __syncthreads();

    const uint32_t* src = d_voxels + (size_t)chunk_idx * (size_t)(256 * height);
    uint8_t* dst = d_voxels_u8 + (size_t)d_chunk_offsets[chunk_idx];

    for (uint32_t ry = 0; ry < packed_layers; ++ry) {
        uint32_t st = src[(size_t)ry * 256ULL + (size_t)tid];
        uint8_t idx = 0u;
        if (st < pal_len && s_pal[st] == st) {
            idx = (uint8_t)st;
        } else {
            for (uint32_t p = 0; p < pal_len; ++p) {
                if (s_pal[p] == st) { idx = (uint8_t)p; break; }
            }
        }
        dst[(size_t)ry * 256ULL + (size_t)tid] = idx;
    }
}

extern "C" int32_t ct_cuda_abi_version(void) {
    return CT_CUDA_ABI_VERSION;
}

extern "C" int32_t ct_cuda_available(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        return 0;
    }
    return 1;
}

extern "C" int32_t ct_cuda_device_info(
    uint8_t* name_buf,
    size_t name_cap,
    int32_t* out_sm_count,
    int32_t* out_vram_mb
) {
    if (!ct_cuda_available()) return 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 0;
    if (name_buf && name_cap > 0) {
        size_t len = strlen(prop.name);
        if (len >= name_cap) len = name_cap - 1;
        memcpy(name_buf, prop.name, len);
        name_buf[len] = '\0';
    }
    if (out_sm_count) *out_sm_count = prop.multiProcessorCount;
    if (out_vram_mb) *out_vram_mb = (int32_t)(prop.totalGlobalMem / (1024ULL * 1024ULL));
    return 1;
}

static void ct_destroy_slot(CtCudaSlot* s) {
    if (s->stream) cudaStreamDestroy(s->stream);
    if (s->d_coords_xz) cudaFree(s->d_coords_xz);
    if (s->d_voxels) cudaFree(s->d_voxels);
    if (s->d_voxels_u8) cudaFree(s->d_voxels_u8);
    if (s->d_biomes) cudaFree(s->d_biomes);
    if (s->d_max_ne) cudaFree(s->d_max_ne);
    if (s->d_batch_max_ne) cudaFree(s->d_batch_max_ne);
    if (s->d_chunk_layers) cudaFree(s->d_chunk_layers);
    if (s->d_chunk_offsets) cudaFree(s->d_chunk_offsets);
    if (s->d_total_packed_bytes) cudaFree(s->d_total_packed_bytes);
    if (s->d_spec_stats) cudaFree(s->d_spec_stats);
    if (s->h_coords_pinned) cudaFreeHost(s->h_coords_pinned);
    if (s->h_voxels_pinned) cudaFreeHost(s->h_voxels_pinned);
    if (s->h_voxels_u8_pinned) cudaFreeHost(s->h_voxels_u8_pinned);
    if (s->h_biomes_pinned) cudaFreeHost(s->h_biomes_pinned);
    if (s->h_max_ne_pinned) cudaFreeHost(s->h_max_ne_pinned);
    if (s->h_batch_max_ne_pinned) cudaFreeHost(s->h_batch_max_ne_pinned);
    if (s->h_chunk_layers_pinned) cudaFreeHost(s->h_chunk_layers_pinned);
    if (s->h_chunk_offsets_pinned) cudaFreeHost(s->h_chunk_offsets_pinned);
    if (s->h_total_packed_bytes_pinned) cudaFreeHost(s->h_total_packed_bytes_pinned);
    if (s->h_spec_stats_pinned) cudaFreeHost(s->h_spec_stats_pinned);
    memset(s, 0, sizeof(CtCudaSlot));
}

static int ct_init_slot(CtCudaSlot* s, uint32_t max_batch_chunks, int32_t height, int32_t layers, int alloc_full_voxels_host) {
    size_t vox_bytes = (size_t)max_batch_chunks * (size_t)height * 256ULL * sizeof(uint32_t);
    size_t vox_u8_bytes = (size_t)max_batch_chunks * (size_t)height * 256ULL * sizeof(uint8_t);
    size_t bio_bytes = (size_t)max_batch_chunks * (size_t)layers * 16ULL * sizeof(uint16_t);
    size_t crd_bytes = (size_t)max_batch_chunks * 2ULL * sizeof(int32_t);
    size_t mne_bytes = (size_t)max_batch_chunks * sizeof(int32_t);
    size_t lay_bytes = (size_t)max_batch_chunks * sizeof(uint32_t);
    size_t off_bytes = (size_t)max_batch_chunks * sizeof(uint64_t);

    if (cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking) != cudaSuccess) return 0;
    if (cudaMalloc((void**)&s->d_coords_xz, crd_bytes) != cudaSuccess) return 0;
    if (cudaMalloc((void**)&s->d_voxels, vox_bytes) != cudaSuccess) return 0;
    if (cudaMalloc((void**)&s->d_voxels_u8, vox_u8_bytes) != cudaSuccess) return 0;
    if (cudaMalloc((void**)&s->d_biomes, bio_bytes) != cudaSuccess) return 0;
    if (cudaMalloc((void**)&s->d_max_ne, mne_bytes) != cudaSuccess) return 0;
    if (cudaMalloc((void**)&s->d_batch_max_ne, sizeof(int32_t)) != cudaSuccess) return 0;
    if (cudaMalloc((void**)&s->d_chunk_layers, lay_bytes) != cudaSuccess) return 0;
    if (cudaMalloc((void**)&s->d_chunk_offsets, off_bytes) != cudaSuccess) return 0;
    if (cudaMalloc((void**)&s->d_total_packed_bytes, sizeof(uint64_t)) != cudaSuccess) return 0;
    if (cudaMalloc((void**)&s->d_spec_stats, sizeof(CtSpecStats)) != cudaSuccess) return 0;

    if (cudaMallocHost((void**)&s->h_coords_pinned, crd_bytes) != cudaSuccess) return 0;
    if (alloc_full_voxels_host) {
        if (cudaMallocHost((void**)&s->h_voxels_pinned, vox_bytes) != cudaSuccess) return 0;
    }
    if (cudaMallocHost((void**)&s->h_voxels_u8_pinned, vox_u8_bytes) != cudaSuccess) return 0;
    if (cudaMallocHost((void**)&s->h_biomes_pinned, bio_bytes) != cudaSuccess) return 0;
    if (cudaMallocHost((void**)&s->h_max_ne_pinned, mne_bytes) != cudaSuccess) return 0;
    if (cudaMallocHost((void**)&s->h_batch_max_ne_pinned, sizeof(int32_t)) != cudaSuccess) return 0;
    if (cudaMallocHost((void**)&s->h_chunk_layers_pinned, lay_bytes) != cudaSuccess) return 0;
    if (cudaMallocHost((void**)&s->h_chunk_offsets_pinned, off_bytes) != cudaSuccess) return 0;
    if (cudaMallocHost((void**)&s->h_total_packed_bytes_pinned, sizeof(uint64_t)) != cudaSuccess) return 0;
    if (cudaMallocHost((void**)&s->h_spec_stats_pinned, sizeof(CtSpecStats)) != cudaSuccess) return 0;
    memset(s->h_spec_stats_pinned, 0, sizeof(CtSpecStats));
    s->active_count = 0u;
    return 1;
}

extern "C" uint64_t ct_cuda_config_create(const CtGenConfigDesc* cfg, uint32_t max_batch_chunks) {
    if (!cfg || max_batch_chunks == 0u || cfg->height <= 0 || !ct_cuda_available()) {
        return 0ULL;
    }
    CtCudaContext* ctx = (CtCudaContext*)calloc(1, sizeof(CtCudaContext));
    if (!ctx) return 0ULL;

    ctx->max_batch = max_batch_chunks;
    ctx->height = cfg->height;
    ctx->layers = (cfg->height + 3) / 4;
    memcpy(&ctx->h_cfg_copy, cfg, sizeof(CtGenConfigDesc));

    if (cudaMalloc((void**)&ctx->d_cfg, sizeof(CtGenConfigDesc)) != cudaSuccess) goto fail;
    if (cudaMemcpy(ctx->d_cfg, cfg, sizeof(CtGenConfigDesc), cudaMemcpyHostToDevice) != cudaSuccess) goto fail;

    for (uint32_t i = 0; i < CT_CUDA_PIPELINE_SLOTS; ++i) {
        // Only slot 0 needs the legacy uncompressed u32 host staging buffer (`ct_cuda_generate_batch`).
        if (!ct_init_slot(&ctx->slots[i], max_batch_chunks, ctx->height, ctx->layers, i == 0u)) goto fail;
    }

    return (uint64_t)(uintptr_t)ctx;

fail:
    ct_cuda_config_destroy((uint64_t)(uintptr_t)ctx);
    return 0ULL;
}

extern "C" void ct_cuda_config_destroy(uint64_t handle) {
    if (handle == 0ULL) return;
    CtCudaContext* ctx = (CtCudaContext*)(uintptr_t)handle;
    for (uint32_t i = 0; i < CT_CUDA_PIPELINE_SLOTS; ++i) {
        ct_destroy_slot(&ctx->slots[i]);
    }
    if (ctx->d_cfg) cudaFree(ctx->d_cfg);
    free(ctx);
}

static int32_t ct_dispatch_terrain_kernel(CtCudaContext* ctx, CtCudaSlot* s, int32_t mode, uint64_t seed, uint32_t count) {
    int32_t spec_kind = ct_mode_to_spec_kind(mode);
    if (spec_kind >= 0) {
        if (cudaMemsetAsync(s->d_spec_stats, 0, sizeof(CtSpecStats), s->stream) != cudaSuccess) return -14;
        ct_launch_speculative(spec_kind, ctx->d_cfg, seed, s->d_coords_xz, count, s->d_voxels, s->d_biomes, s->d_max_ne, s->d_spec_stats, s->stream);
        if (cudaGetLastError() != cudaSuccess) return -10;
        if (cudaMemcpyAsync(s->h_spec_stats_pinned, s->d_spec_stats, sizeof(CtSpecStats), cudaMemcpyDeviceToHost, s->stream) != cudaSuccess) return -15;
        return 0;
    }
    if (mode == CT_CUDA_MODE_FAST_F32 || mode == CT_CUDA_MODE_FAST_F32_GPU_ONLY) {
        ct_launch_fast_f32(ctx->d_cfg, seed, s->d_coords_xz, count, s->d_voxels, s->d_biomes, s->d_max_ne, s->stream);
    } else {
        ct_launch_exact_f64(ctx->d_cfg, seed, s->d_coords_xz, count, s->d_voxels, s->d_biomes, s->d_max_ne, s->stream);
    }
    if (cudaGetLastError() != cudaSuccess) return -10;
    return 0;
}

extern "C" int32_t ct_cuda_get_spec_stats(uint64_t handle, uint32_t slot, CtSpecStats* out_stats) {
    if (handle == 0ULL || slot >= CT_CUDA_PIPELINE_SLOTS || !out_stats) return -1;
    CtCudaContext* ctx = (CtCudaContext*)(uintptr_t)handle;
    *out_stats = *ctx->slots[slot].h_spec_stats_pinned;
    return 0;
}

extern "C" int32_t ct_cuda_probe_spec_errors(uint64_t handle, double out_max_err[5], double out_cert_bound[5]) {
    if (handle == 0ULL || !out_max_err || !out_cert_bound) return -1;
    CtCudaContext* ctx = (CtCudaContext*)(uintptr_t)handle;
    CtCudaSlot* s = &ctx->slots[0];
    double* d_err = NULL;
    if (cudaMalloc((void**)&d_err, 5 * sizeof(double)) != cudaSuccess) return -2;
    if (cudaMemsetAsync(d_err, 0, 5 * sizeof(double), s->stream) != cudaSuccess) { cudaFree(d_err); return -3; }
    ct_launch_probe_spec_errors(ctx->d_cfg, d_err, s->stream);
    if (cudaGetLastError() != cudaSuccess) { cudaFree(d_err); return -4; }
    if (cudaMemcpyAsync(out_max_err, d_err, 5 * sizeof(double), cudaMemcpyDeviceToHost, s->stream) != cudaSuccess) { cudaFree(d_err); return -5; }
    if (cudaStreamSynchronize(s->stream) != cudaSuccess) { cudaFree(d_err); return -6; }
    cudaFree(d_err);
    ct_get_cert_bounds(out_cert_bound);
    return 0;
}

extern "C" int32_t ct_cuda_generate_batch_compact(
    uint64_t handle,
    int32_t mode,
    uint64_t seed,
    const int32_t* coords_xz,
    uint32_t count,
    uint8_t* out_voxels_u8,
    uint16_t* out_biomes,
    int32_t* out_max_ne,
    int32_t* out_packed_layers
) {
    if (handle == 0ULL || !coords_xz || count == 0u) return -1;
    CtCudaContext* ctx = (CtCudaContext*)(uintptr_t)handle;
    if (count > ctx->max_batch || ctx->h_cfg_copy.compact_palette_len == 0u) return -2;

    CtCudaSlot* s = &ctx->slots[0];
    size_t crd_bytes = (size_t)count * 2ULL * sizeof(int32_t);
    size_t bio_bytes = (size_t)count * (size_t)ctx->layers * 16ULL * sizeof(uint16_t);
    size_t mne_bytes = (size_t)count * sizeof(int32_t);

    memcpy(s->h_coords_pinned, coords_xz, crd_bytes);
    if (cudaMemcpyAsync(s->d_coords_xz, s->h_coords_pinned, crd_bytes, cudaMemcpyHostToDevice, s->stream) != cudaSuccess)
        return -3;

    int32_t krc = ct_dispatch_terrain_kernel(ctx, s, mode, seed, count);
    if (krc != 0) return krc;

    k_reduce_batch_max_ne<<<1, 256, 0, s->stream>>>(s->d_max_ne, count, s->d_batch_max_ne);
    if (cudaGetLastError() != cudaSuccess) return -11;
    k_pack_voxels_u8<<<count, 256, 0, s->stream>>>(ctx->d_cfg, s->d_voxels, s->d_batch_max_ne, count, ctx->height, s->d_voxels_u8);
    if (cudaGetLastError() != cudaSuccess) return -12;

    if (cudaMemcpyAsync(s->h_batch_max_ne_pinned, s->d_batch_max_ne, sizeof(int32_t), cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
        return -4;
    if (cudaMemcpyAsync(s->h_max_ne_pinned, s->d_max_ne, mne_bytes, cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
        return -5;
    if (cudaMemcpyAsync(s->h_biomes_pinned, s->d_biomes, bio_bytes, cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
        return -6;
    if (cudaStreamSynchronize(s->stream) != cudaSuccess) return -7;

    int32_t bmax = *s->h_batch_max_ne_pinned;
    int32_t packed_layers = (bmax >= 0) ? (bmax + 1) : 0;
    if (packed_layers > ctx->height) packed_layers = ctx->height;
    if (out_packed_layers) *out_packed_layers = packed_layers;

    if (packed_layers > 0) {
        size_t packed_bytes = (size_t)count * (size_t)packed_layers * 256ULL;
        if (cudaMemcpyAsync(s->h_voxels_u8_pinned, s->d_voxels_u8, packed_bytes, cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
            return -8;
        if (cudaStreamSynchronize(s->stream) != cudaSuccess) return -9;
        if (out_voxels_u8) memcpy(out_voxels_u8, s->h_voxels_u8_pinned, packed_bytes);
    }
    s->active_count = count;
    if (out_biomes) memcpy(out_biomes, s->h_biomes_pinned, bio_bytes);
    if (out_max_ne) memcpy(out_max_ne, s->h_max_ne_pinned, mne_bytes);
    return 0;
}

extern "C" int32_t ct_cuda_unpack_pinned_chunk(
    uint64_t handle,
    uint32_t chunk_idx,
    uint32_t packed_layers,
    uint32_t prev_dirty_layers,
    uint32_t* dst_voxels,
    size_t dst_voxels_len,
    uint16_t* dst_biomes,
    size_t dst_biomes_len,
    int32_t* out_max_ne
) {
    if (handle == 0ULL || !dst_voxels || !dst_biomes) return -1;
    CtCudaContext* ctx = (CtCudaContext*)(uintptr_t)handle;
    CtCudaSlot* s = &ctx->slots[0];
    if (chunk_idx >= ctx->max_batch) return -2;

    uint32_t h = (uint32_t)ctx->height;
    size_t need_vox = (size_t)h * 256ULL;
    size_t need_bio = (size_t)ctx->layers * 16ULL;
    if (dst_voxels_len < need_vox || dst_biomes_len < need_bio) return -3;

    if (packed_layers > h) packed_layers = h;
    if (prev_dirty_layers > h) prev_dirty_layers = h;

    const uint32_t* pal = ctx->h_cfg_copy.compact_palette;
    const uint8_t* src_u8 = s->h_voxels_u8_pinned + (size_t)chunk_idx * (size_t)(packed_layers * 256u);
    size_t n_packed = (size_t)packed_layers * 256ULL;
    for (size_t i = 0; i < n_packed; ++i) {
        dst_voxels[i] = pal[src_u8[i]];
    }
    if (prev_dirty_layers > packed_layers) {
        size_t fill_start = n_packed;
        size_t fill_count = (size_t)(prev_dirty_layers - packed_layers) * 256ULL;
        uint32_t air = ctx->h_cfg_copy.air_state;
        if (air == 0u) {
            memset(dst_voxels + fill_start, 0, fill_count * sizeof(uint32_t));
        } else {
            uint32_t* p = dst_voxels + fill_start;
            for (size_t k = 0; k < fill_count; ++k) {
                p[k] = air;
            }
        }
    }

    memcpy(dst_biomes, s->h_biomes_pinned + (size_t)chunk_idx * need_bio, need_bio * sizeof(uint16_t));
    if (out_max_ne) *out_max_ne = s->h_max_ne_pinned[chunk_idx];
    return 0;
}

extern "C" int32_t ct_cuda_submit_batch_ragged(
    uint64_t handle,
    uint32_t slot,
    int32_t mode,
    uint64_t seed,
    const int32_t* coords_xz,
    uint32_t count
) {
    if (handle == 0ULL || slot >= CT_CUDA_PIPELINE_SLOTS || !coords_xz || count == 0u) return -1;
    CtCudaContext* ctx = (CtCudaContext*)(uintptr_t)handle;
    if (count > ctx->max_batch || ctx->h_cfg_copy.compact_palette_len == 0u) return -2;

    CtCudaSlot* s = &ctx->slots[slot];
    s->active_count = 0u;
    size_t crd_bytes = (size_t)count * 2ULL * sizeof(int32_t);
    size_t bio_bytes = (size_t)count * (size_t)ctx->layers * 16ULL * sizeof(uint16_t);
    size_t mne_bytes = (size_t)count * sizeof(int32_t);
    size_t lay_bytes = (size_t)count * sizeof(uint32_t);
    size_t off_bytes = (size_t)count * sizeof(uint64_t);

    memcpy(s->h_coords_pinned, coords_xz, crd_bytes);
    if (cudaMemcpyAsync(s->d_coords_xz, s->h_coords_pinned, crd_bytes, cudaMemcpyHostToDevice, s->stream) != cudaSuccess)
        return -3;

    int32_t krc = ct_dispatch_terrain_kernel(ctx, s, mode, seed, count);
    if (krc != 0) return krc;

    k_build_ragged_offsets<<<1, 1, 0, s->stream>>>(
        s->d_max_ne, count, ctx->height, s->d_chunk_layers, s->d_chunk_offsets, s->d_total_packed_bytes
    );
    if (cudaGetLastError() != cudaSuccess) return -11;

    k_pack_voxels_u8_ragged<<<count, 256, 0, s->stream>>>(
        ctx->d_cfg, s->d_voxels, s->d_chunk_layers, s->d_chunk_offsets, count, ctx->height, s->d_voxels_u8
    );
    if (cudaGetLastError() != cudaSuccess) return -12;

    // Queue asynchronous metadata + biome D2H immediately; return without blocking host!
    if (cudaMemcpyAsync(s->h_total_packed_bytes_pinned, s->d_total_packed_bytes, sizeof(uint64_t), cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
        return -4;
    if (cudaMemcpyAsync(s->h_chunk_layers_pinned, s->d_chunk_layers, lay_bytes, cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
        return -4;
    if (cudaMemcpyAsync(s->h_chunk_offsets_pinned, s->d_chunk_offsets, off_bytes, cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
        return -4;
    if (cudaMemcpyAsync(s->h_max_ne_pinned, s->d_max_ne, mne_bytes, cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
        return -5;
    if (cudaMemcpyAsync(s->h_biomes_pinned, s->d_biomes, bio_bytes, cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
        return -6;

    s->active_count = count;
    return 0;
}

extern "C" int32_t ct_cuda_finish_batch_ragged(
    uint64_t handle,
    uint32_t slot,
    uint64_t* out_total_packed_bytes
) {
    if (handle == 0ULL || slot >= CT_CUDA_PIPELINE_SLOTS) return -1;
    CtCudaContext* ctx = (CtCudaContext*)(uintptr_t)handle;
    CtCudaSlot* s = &ctx->slots[slot];
    if (s->active_count == 0u) return -2;

    if (cudaStreamSynchronize(s->stream) != cudaSuccess) return -7;

    uint64_t total_bytes = *s->h_total_packed_bytes_pinned;
    uint64_t max_bytes = (uint64_t)s->active_count * (uint64_t)ctx->height * 256ULL;
    if (total_bytes > max_bytes) return -8;

    if (total_bytes > 0ULL) {
        if (cudaMemcpyAsync(s->h_voxels_u8_pinned, s->d_voxels_u8, (size_t)total_bytes, cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
            return -9;
        if (cudaStreamSynchronize(s->stream) != cudaSuccess) return -13;
    }
    if (out_total_packed_bytes) *out_total_packed_bytes = total_bytes;
    return 0;
}

extern "C" int32_t ct_cuda_unpack_pinned_chunk_slot(
    uint64_t handle,
    uint32_t slot,
    uint32_t chunk_idx,
    uint32_t prev_dirty_layers,
    uint32_t* dst_voxels,
    size_t dst_voxels_len,
    uint16_t* dst_biomes,
    size_t dst_biomes_len,
    int32_t* out_max_ne
) {
    if (handle == 0ULL || slot >= CT_CUDA_PIPELINE_SLOTS || !dst_voxels || !dst_biomes) return -1;
    CtCudaContext* ctx = (CtCudaContext*)(uintptr_t)handle;
    CtCudaSlot* s = &ctx->slots[slot];
    if (chunk_idx >= s->active_count) return -2;

    uint32_t h = (uint32_t)ctx->height;
    size_t need_vox = (size_t)h * 256ULL;
    size_t need_bio = (size_t)ctx->layers * 16ULL;
    if (dst_voxels_len < need_vox || dst_biomes_len < need_bio) return -3;

    uint32_t packed_layers = s->h_chunk_layers_pinned[chunk_idx];
    uint64_t byte_off = s->h_chunk_offsets_pinned[chunk_idx];
    uint64_t total_bytes = *s->h_total_packed_bytes_pinned;
    if (packed_layers > h) return -4;
    size_t n_packed = (size_t)packed_layers * 256ULL;
    if (byte_off > total_bytes || n_packed > (size_t)(total_bytes - byte_off)) return -5;
    if (prev_dirty_layers > h) prev_dirty_layers = h;

    const uint32_t* pal = ctx->h_cfg_copy.compact_palette;
    const uint8_t* src_u8 = s->h_voxels_u8_pinned + (size_t)byte_off;
    for (size_t i = 0; i < n_packed; ++i) {
        dst_voxels[i] = pal[src_u8[i]];
    }
    if (prev_dirty_layers > packed_layers) {
        size_t fill_start = n_packed;
        size_t fill_count = (size_t)(prev_dirty_layers - packed_layers) * 256ULL;
        uint32_t air = ctx->h_cfg_copy.air_state;
        if (air == 0u) {
            memset(dst_voxels + fill_start, 0, fill_count * sizeof(uint32_t));
        } else {
            uint32_t* p = dst_voxels + fill_start;
            for (size_t k = 0; k < fill_count; ++k) {
                p[k] = air;
            }
        }
    }

    memcpy(dst_biomes, s->h_biomes_pinned + (size_t)chunk_idx * need_bio, need_bio * sizeof(uint16_t));
    if (out_max_ne) *out_max_ne = s->h_max_ne_pinned[chunk_idx];
    return 0;
}

extern "C" int32_t ct_cuda_generate_batch(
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
) {
    if (handle == 0ULL || !coords_xz || count == 0u) return -1;
    CtCudaContext* ctx = (CtCudaContext*)(uintptr_t)handle;
    if (count > ctx->max_batch) return -2;

    size_t need_vox = (size_t)count * (size_t)ctx->height * 256ULL;
    size_t need_bio = (size_t)count * (size_t)ctx->layers * 16ULL;
    size_t need_mne = (size_t)count;
    bool gpu_only = ct_mode_is_gpu_only(mode);
    if (!gpu_only) {
        if (out_voxels && out_voxels_len < need_vox) return -8;
        if (out_biomes && out_biomes_len < need_bio) return -8;
        if (out_max_ne && out_max_ne_len < need_mne) return -8;
    }

    CtCudaSlot* s = &ctx->slots[0];
    size_t crd_bytes = (size_t)count * 2ULL * sizeof(int32_t);
    size_t vox_bytes = need_vox * sizeof(uint32_t);
    size_t bio_bytes = need_bio * sizeof(uint16_t);
    size_t mne_bytes = need_mne * sizeof(int32_t);

    memcpy(s->h_coords_pinned, coords_xz, crd_bytes);
    if (cudaMemcpyAsync(s->d_coords_xz, s->h_coords_pinned, crd_bytes, cudaMemcpyHostToDevice, s->stream) != cudaSuccess)
        return -3;

    int32_t krc = ct_dispatch_terrain_kernel(ctx, s, mode, seed, count);
    if (krc != 0) return krc;

    if (!gpu_only) {
        if (out_voxels) {
            if (cudaMemcpyAsync(s->h_voxels_pinned, s->d_voxels, vox_bytes, cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
                return -4;
        }
        if (out_biomes) {
            if (cudaMemcpyAsync(s->h_biomes_pinned, s->d_biomes, bio_bytes, cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
                return -5;
        }
        if (out_max_ne) {
            if (cudaMemcpyAsync(s->h_max_ne_pinned, s->d_max_ne, mne_bytes, cudaMemcpyDeviceToHost, s->stream) != cudaSuccess)
                return -6;
        }
    }

    cudaError_t sync_err = cudaStreamSynchronize(s->stream);
    if (sync_err != cudaSuccess) return -7;

    if (!gpu_only) {
        if (out_voxels) memcpy(out_voxels, s->h_voxels_pinned, vox_bytes);
        if (out_biomes) memcpy(out_biomes, s->h_biomes_pinned, bio_bytes);
        if (out_max_ne) memcpy(out_max_ne, s->h_max_ne_pinned, mne_bytes);
    }
    return 0;
}
