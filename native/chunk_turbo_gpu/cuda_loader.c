#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <ctype.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Safe shared-library discovery helper:
//   1. Explicit env var path (if non-empty)
//   2. Standard dynamic linker path (`soname`)
//   3. Executable-sibling paths (`<exe_dir>/<soname>`, `<exe_dir>/native/<soname>`)
// Never searches untrusted current working directory.
static void* ct_dlopen_safe(const char* env_var, const char* soname) {
    const char* env_path = getenv(env_var);
    if (env_path && env_path[0]) {
        return dlopen(env_path, RTLD_NOW | RTLD_LOCAL);
    }
    void* h = dlopen(soname, RTLD_NOW | RTLD_LOCAL);
    if (h) return h;

    char exe_buf[512];
    ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
        exe_buf[n] = '\0';
        char* slash = strrchr(exe_buf, '/');
        if (slash) {
            *slash = '\0';
            char cand[768];
            snprintf(cand, sizeof(cand), "%s/%s", exe_buf, soname);
            h = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
            if (h) return h;
            snprintf(cand, sizeof(cand), "%s/native/%s", exe_buf, soname);
            h = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
            if (h) return h;
        }
    }
    return NULL;
}

static int ct_str_ieq(const char* a, const char* b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
        a++; b++;
    }
    return *a == '\0' && *b == '\0';
}

#define CT_EXPECTED_CUDA_ABI_VERSION 4

typedef int32_t (*fn_abi_version_t)(void);
typedef int32_t (*fn_available_t)(void);
typedef int32_t (*fn_device_info_t)(uint8_t*, size_t, int32_t*, int32_t*);
typedef uint64_t (*fn_config_create_t)(const void*, uint32_t);
typedef void (*fn_config_destroy_t)(uint64_t);
typedef int32_t (*fn_generate_batch_t)(
    uint64_t, int32_t, uint64_t, const int32_t*, uint32_t,
    uint32_t*, size_t, uint16_t*, size_t, int32_t*, size_t
);
typedef int32_t (*fn_generate_batch_compact_t)(
    uint64_t, int32_t, uint64_t, const int32_t*, uint32_t,
    uint8_t*, uint16_t*, int32_t*, int32_t*
);
typedef int32_t (*fn_unpack_pinned_chunk_t)(
    uint64_t, uint32_t, uint32_t, uint32_t,
    uint32_t*, size_t, uint16_t*, size_t, int32_t*
);
typedef int32_t (*fn_submit_batch_ragged_t)(
    uint64_t, uint32_t, int32_t, uint64_t, const int32_t*, uint32_t
);
typedef int32_t (*fn_finish_batch_ragged_t)(
    uint64_t, uint32_t, uint64_t*
);
typedef int32_t (*fn_unpack_pinned_chunk_slot_t)(
    uint64_t, uint32_t, uint32_t, uint32_t,
    uint32_t*, size_t, uint16_t*, size_t, int32_t*
);
typedef int32_t (*fn_get_spec_stats_t)(uint64_t, uint32_t, void*);
typedef int32_t (*fn_probe_spec_errors_t)(uint64_t, double*, double*);

static pthread_once_t g_load_once = PTHREAD_ONCE_INIT;
static void* g_cuda_so = NULL;
static int g_abi_ready = 0;
static fn_available_t g_available = NULL;
static fn_device_info_t g_device_info = NULL;
static fn_config_create_t g_config_create = NULL;
static fn_config_destroy_t g_config_destroy = NULL;
static fn_generate_batch_t g_generate_batch = NULL;
static fn_generate_batch_compact_t g_generate_batch_compact = NULL;
static fn_unpack_pinned_chunk_t g_unpack_pinned_chunk = NULL;
static fn_submit_batch_ragged_t g_submit_batch_ragged = NULL;
static fn_finish_batch_ragged_t g_finish_batch_ragged = NULL;
static fn_unpack_pinned_chunk_slot_t g_unpack_pinned_chunk_slot = NULL;
static fn_get_spec_stats_t g_get_spec_stats = NULL;
static fn_probe_spec_errors_t g_probe_spec_errors = NULL;

static void ct_load_impl(void) {
    const char* disable = getenv("CHUNK_TURBO_DISABLE_CUDA");
    if (disable && disable[0] == '1') return;

    g_cuda_so = ct_dlopen_safe("CHUNK_TURBO_CUDA_LIB", "libchunk_turbo_cuda.so");
    if (!g_cuda_so) return;

    // Enforce explicit ABI version handshake before resolving or publishing any entrypoints.
    fn_abi_version_t f_abi = (fn_abi_version_t)dlsym(g_cuda_so, "ct_cuda_abi_version");
    if (!f_abi || f_abi() != CT_EXPECTED_CUDA_ABI_VERSION) {
        dlclose(g_cuda_so);
        g_cuda_so = NULL;
        return;
    }

    fn_available_t f_avail = (fn_available_t)dlsym(g_cuda_so, "ct_cuda_available");
    fn_device_info_t f_info = (fn_device_info_t)dlsym(g_cuda_so, "ct_cuda_device_info");
    fn_config_create_t f_create = (fn_config_create_t)dlsym(g_cuda_so, "ct_cuda_config_create");
    fn_config_destroy_t f_destroy = (fn_config_destroy_t)dlsym(g_cuda_so, "ct_cuda_config_destroy");
    fn_generate_batch_t f_gen = (fn_generate_batch_t)dlsym(g_cuda_so, "ct_cuda_generate_batch");
    fn_generate_batch_compact_t f_gen_c = (fn_generate_batch_compact_t)dlsym(g_cuda_so, "ct_cuda_generate_batch_compact");
    fn_unpack_pinned_chunk_t f_unpack = (fn_unpack_pinned_chunk_t)dlsym(g_cuda_so, "ct_cuda_unpack_pinned_chunk");
    fn_submit_batch_ragged_t f_sub_r = (fn_submit_batch_ragged_t)dlsym(g_cuda_so, "ct_cuda_submit_batch_ragged");
    fn_finish_batch_ragged_t f_fin_r = (fn_finish_batch_ragged_t)dlsym(g_cuda_so, "ct_cuda_finish_batch_ragged");
    fn_unpack_pinned_chunk_slot_t f_unp_s = (fn_unpack_pinned_chunk_slot_t)dlsym(g_cuda_so, "ct_cuda_unpack_pinned_chunk_slot");
    fn_get_spec_stats_t f_stats = (fn_get_spec_stats_t)dlsym(g_cuda_so, "ct_cuda_get_spec_stats");
    fn_probe_spec_errors_t f_probe = (fn_probe_spec_errors_t)dlsym(g_cuda_so, "ct_cuda_probe_spec_errors");

    // Validate the complete ABI atomically before publishing any symbol.
    if (!f_avail || !f_info || !f_create || !f_destroy || !f_gen || !f_gen_c || !f_unpack
        || !f_sub_r || !f_fin_r || !f_unp_s || !f_stats || !f_probe) {
        dlclose(g_cuda_so);
        g_cuda_so = NULL;
        return;
    }
    g_available = f_avail;
    g_device_info = f_info;
    g_config_create = f_create;
    g_config_destroy = f_destroy;
    g_generate_batch = f_gen;
    g_generate_batch_compact = f_gen_c;
    g_unpack_pinned_chunk = f_unpack;
    g_submit_batch_ragged = f_sub_r;
    g_finish_batch_ragged = f_fin_r;
    g_unpack_pinned_chunk_slot = f_unp_s;
    g_get_spec_stats = f_stats;
    g_probe_spec_errors = f_probe;
    g_abi_ready = 1;
}

static void ct_ensure_loaded(void) {
    pthread_once(&g_load_once, ct_load_impl);
}

int32_t ct_shim_available(void) {
    ct_ensure_loaded();
    if (!g_abi_ready) return 0;
    return g_available();
}

int32_t ct_shim_device_info(uint8_t* name_buf, size_t name_cap, int32_t* out_sm_count, int32_t* out_vram_mb) {
    ct_ensure_loaded();
    if (!g_abi_ready) return 0;
    return g_device_info(name_buf, name_cap, out_sm_count, out_vram_mb);
}

uint64_t ct_shim_config_create(const void* cfg, uint32_t max_batch_chunks) {
    ct_ensure_loaded();
    if (!g_abi_ready) return 0ULL;
    return g_config_create(cfg, max_batch_chunks);
}

void ct_shim_config_destroy(uint64_t handle) {
    if (!g_abi_ready) return;
    g_config_destroy(handle);
}

int32_t ct_shim_generate_batch(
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
    if (!g_abi_ready) return -99;
    return g_generate_batch(
        handle, mode, seed, coords_xz, count,
        out_voxels, out_voxels_len,
        out_biomes, out_biomes_len,
        out_max_ne, out_max_ne_len
    );
}

int32_t ct_shim_generate_batch_compact(
    uint64_t handle,
    int32_t mode,
    uint64_t seed,
    const int32_t* coords_xz,
    uint32_t count,
    int32_t* out_packed_layers
) {
    if (!g_abi_ready) return -99;
    return g_generate_batch_compact(handle, mode, seed, coords_xz, count, NULL, NULL, NULL, out_packed_layers);
}

int32_t ct_shim_unpack_pinned_chunk(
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
    if (!g_abi_ready) return -99;
    return g_unpack_pinned_chunk(
        handle, chunk_idx, packed_layers, prev_dirty_layers,
        dst_voxels, dst_voxels_len, dst_biomes, dst_biomes_len, out_max_ne
    );
}

int32_t ct_shim_submit_batch_ragged(
    uint64_t handle,
    uint32_t slot,
    int32_t mode,
    uint64_t seed,
    const int32_t* coords_xz,
    uint32_t count
) {
    if (!g_abi_ready) return -99;
    return g_submit_batch_ragged(handle, slot, mode, seed, coords_xz, count);
}

int32_t ct_shim_finish_batch_ragged(
    uint64_t handle,
    uint32_t slot,
    uint64_t* out_total_packed_bytes
) {
    if (!g_abi_ready) return -99;
    return g_finish_batch_ragged(handle, slot, out_total_packed_bytes);
}

int32_t ct_shim_unpack_pinned_chunk_slot(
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
    if (!g_abi_ready) return -99;
    return g_unpack_pinned_chunk_slot(
        handle, slot, chunk_idx, prev_dirty_layers,
        dst_voxels, dst_voxels_len, dst_biomes, dst_biomes_len, out_max_ne
    );
}

int32_t ct_shim_get_spec_stats(uint64_t handle, uint32_t slot, void* out_stats) {
    if (!g_abi_ready) return -99;
    return g_get_spec_stats(handle, slot, out_stats);
}

int32_t ct_shim_probe_spec_errors(uint64_t handle, double* out_max_err, double* out_cert_bound) {
    if (!g_abi_ready) return -99;
    return g_probe_spec_errors(handle, out_max_err, out_cert_bound);
}

// ============================================================================
// Optional cross-vendor Vulkan Compute loader (`libchunk_turbo_vulkan.so`)
// ============================================================================

#define CT_EXPECTED_VK_ABI_VERSION 1

typedef int32_t (*fn_vk_device_info_t)(uint8_t*, size_t, uint32_t*, uint32_t*, int32_t*, int32_t*);
typedef int32_t (*fn_vk_get_spec_stats_t)(uint64_t, void*);

static pthread_once_t g_vk_load_once = PTHREAD_ONCE_INIT;
static void* g_vk_so = NULL;
static int g_vk_abi_ready = 0;
static fn_available_t g_vk_available = NULL;
static fn_vk_device_info_t g_vk_device_info = NULL;
static fn_config_create_t g_vk_config_create = NULL;
static fn_config_destroy_t g_vk_config_destroy = NULL;
static fn_generate_batch_compact_t g_vk_generate_batch_compact = NULL;
static fn_unpack_pinned_chunk_t g_vk_unpack_pinned_chunk = NULL;
static fn_vk_get_spec_stats_t g_vk_get_spec_stats = NULL;

static void ct_vk_load_impl(void) {
    const char* disable = getenv("CHUNK_TURBO_DISABLE_VULKAN");
    if (disable && disable[0] == '1') return;

    g_vk_so = ct_dlopen_safe("CHUNK_TURBO_VULKAN_LIB", "libchunk_turbo_vulkan.so");
    if (!g_vk_so) return;

    fn_abi_version_t f_abi = (fn_abi_version_t)dlsym(g_vk_so, "ct_vk_abi_version");
    if (!f_abi || f_abi() != CT_EXPECTED_VK_ABI_VERSION) {
        dlclose(g_vk_so);
        g_vk_so = NULL;
        return;
    }

    fn_available_t f_avail = (fn_available_t)dlsym(g_vk_so, "ct_vk_available");
    fn_vk_device_info_t f_info = (fn_vk_device_info_t)dlsym(g_vk_so, "ct_vk_device_info");
    fn_config_create_t f_create = (fn_config_create_t)dlsym(g_vk_so, "ct_vk_config_create");
    fn_config_destroy_t f_destroy = (fn_config_destroy_t)dlsym(g_vk_so, "ct_vk_config_destroy");
    fn_generate_batch_compact_t f_gen_c = (fn_generate_batch_compact_t)dlsym(g_vk_so, "ct_vk_generate_batch_compact");
    fn_unpack_pinned_chunk_t f_unpack = (fn_unpack_pinned_chunk_t)dlsym(g_vk_so, "ct_vk_unpack_pinned_chunk");
    fn_vk_get_spec_stats_t f_stats = (fn_vk_get_spec_stats_t)dlsym(g_vk_so, "ct_vk_get_spec_stats");

    if (!f_avail || !f_info || !f_create || !f_destroy || !f_gen_c || !f_unpack || !f_stats) {
        dlclose(g_vk_so);
        g_vk_so = NULL;
        return;
    }
    g_vk_available = f_avail;
    g_vk_device_info = f_info;
    g_vk_config_create = f_create;
    g_vk_config_destroy = f_destroy;
    g_vk_generate_batch_compact = f_gen_c;
    g_vk_unpack_pinned_chunk = f_unpack;
    g_vk_get_spec_stats = f_stats;
    g_vk_abi_ready = 1;
}

static void ct_vk_ensure_loaded(void) {
    pthread_once(&g_vk_load_once, ct_vk_load_impl);
}

int32_t ct_vk_shim_available(void) {
    ct_vk_ensure_loaded();
    if (!g_vk_abi_ready) return 0;
    return g_vk_available();
}

int32_t ct_vk_shim_device_info(
    uint8_t* name_buf, size_t name_cap,
    uint32_t* out_vendor_id, uint32_t* out_device_type,
    int32_t* out_vram_mb, int32_t* out_has_f64
) {
    ct_vk_ensure_loaded();
    if (!g_vk_abi_ready) return 0;
    return g_vk_device_info(name_buf, name_cap, out_vendor_id, out_device_type, out_vram_mb, out_has_f64);
}

uint64_t ct_vk_shim_config_create(const void* cfg, uint32_t max_batch_chunks) {
    ct_vk_ensure_loaded();
    if (!g_vk_abi_ready) return 0ULL;
    return g_vk_config_create(cfg, max_batch_chunks);
}

void ct_vk_shim_config_destroy(uint64_t handle) {
    if (!g_vk_abi_ready) return;
    g_vk_config_destroy(handle);
}

int32_t ct_vk_shim_generate_batch_compact(
    uint64_t handle,
    int32_t mode,
    uint64_t seed,
    const int32_t* coords_xz,
    uint32_t count,
    int32_t* out_packed_layers
) {
    if (!g_vk_abi_ready) return -99;
    return g_vk_generate_batch_compact(handle, mode, seed, coords_xz, count, NULL, NULL, NULL, out_packed_layers);
}

int32_t ct_vk_shim_unpack_pinned_chunk(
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
    if (!g_vk_abi_ready) return -99;
    return g_vk_unpack_pinned_chunk(
        handle, chunk_idx, packed_layers, prev_dirty_layers,
        dst_voxels, dst_voxels_len, dst_biomes, dst_biomes_len, out_max_ne
    );
}

int32_t ct_vk_shim_get_spec_stats(uint64_t handle, void* out_stats) {
    if (!g_vk_abi_ready) return -99;
    return g_vk_get_spec_stats(handle, out_stats);
}

// ============================================================================
// Zero-Config Environment Override Helpers
//   CHUNK_TURBO_BACKEND: auto (0) | cpu (1) | cuda (2) | vulkan (3) |
//                        cuda_f64 (4) | cuda_spec_fp32 (5) | cuda_spec_int16 (6) |
//                        cuda_spec_fp16 (7) | vk_f64 (8) | vk_spec_fp32 (9)
//   CHUNK_TURBO_THREADS: half (-1, default) | full (0) | <positive int N>
//   CHUNK_TURBO_PROBE_ALL_GPUS: 1 => initialize Vulkan even when CUDA is present
// ============================================================================

int32_t ct_shim_env_backend_override(void) {
    const char* v = getenv("CHUNK_TURBO_BACKEND");
    if (!v || !v[0] || ct_str_ieq(v, "auto") || ct_str_ieq(v, "autotune")) return 0;
    if (ct_str_ieq(v, "cpu") || ct_str_ieq(v, "cpumulti")) return 1;
    if (ct_str_ieq(v, "cuda")) return 2;
    if (ct_str_ieq(v, "vulkan") || ct_str_ieq(v, "vk")) return 3;
    if (ct_str_ieq(v, "cuda_f64") || ct_str_ieq(v, "cuda_exact")) return 4;
    if (ct_str_ieq(v, "cuda_spec_fp32") || ct_str_ieq(v, "cuda_fp32")) return 5;
    if (ct_str_ieq(v, "cuda_spec_int16") || ct_str_ieq(v, "cuda_int16")) return 6;
    if (ct_str_ieq(v, "cuda_spec_fp16") || ct_str_ieq(v, "cuda_fp16")) return 7;
    if (ct_str_ieq(v, "vk_f64") || ct_str_ieq(v, "vulkan_f64")) return 8;
    if (ct_str_ieq(v, "vk_spec_fp32") || ct_str_ieq(v, "vulkan_spec_fp32")) return 9;
    return 0;
}

int32_t ct_shim_env_thread_budget(void) {
    const char* v = getenv("CHUNK_TURBO_THREADS");
    if (!v || !v[0] || ct_str_ieq(v, "half")) return -1;
    if (ct_str_ieq(v, "full") || ct_str_ieq(v, "all") || ct_str_ieq(v, "max")) return 0;
    int n = atoi(v);
    return (n > 0) ? n : -1;
}

int32_t ct_shim_env_probe_all_gpus(void) {
    const char* v = getenv("CHUNK_TURBO_PROBE_ALL_GPUS");
    return (v && v[0] == '1') ? 1 : 0;
}
