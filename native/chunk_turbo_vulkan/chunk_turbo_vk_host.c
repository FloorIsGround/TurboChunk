// Cross-vendor Vulkan 1.2 Compute backend for ChunkTurbo.
// Dynamically loads `libvulkan.so.1` via `dlopen` (zero link-time dependency)
// and runs the embedded SPIR-V compute shader (`chunk_turbo_terrain.comp`) on
// AMD RDNA (RADV/AMDVLK), NVIDIA, Intel Arc (ANV), MoltenVK, or CPU llvmpipe.

#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include "chunk_turbo_vulkan.h"
#include "chunk_turbo_vk_spv.h"

#include <dlfcn.h>
#include <ctype.h>
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct VkFns {
    void* lib;
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
    PFN_vkCreateInstance vkCreateInstance;
    PFN_vkDestroyInstance vkDestroyInstance;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceFeatures vkGetPhysicalDeviceFeatures;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties;
    PFN_vkCreateDevice vkCreateDevice;
    PFN_vkDestroyDevice vkDestroyDevice;
    PFN_vkGetDeviceQueue vkGetDeviceQueue;
    PFN_vkCreateBuffer vkCreateBuffer;
    PFN_vkDestroyBuffer vkDestroyBuffer;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements;
    PFN_vkAllocateMemory vkAllocateMemory;
    PFN_vkFreeMemory vkFreeMemory;
    PFN_vkBindBufferMemory vkBindBufferMemory;
    PFN_vkMapMemory vkMapMemory;
    PFN_vkUnmapMemory vkUnmapMemory;
    PFN_vkCreateShaderModule vkCreateShaderModule;
    PFN_vkDestroyShaderModule vkDestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout;
    PFN_vkCreatePipelineCache vkCreatePipelineCache;
    PFN_vkDestroyPipelineCache vkDestroyPipelineCache;
    PFN_vkGetPipelineCacheData vkGetPipelineCacheData;
    PFN_vkCreateComputePipelines vkCreateComputePipelines;
    PFN_vkDestroyPipeline vkDestroyPipeline;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets;
    PFN_vkCreateCommandPool vkCreateCommandPool;
    PFN_vkDestroyCommandPool vkDestroyCommandPool;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers;
    PFN_vkResetCommandBuffer vkResetCommandBuffer;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer;
    PFN_vkEndCommandBuffer vkEndCommandBuffer;
    PFN_vkCmdBindPipeline vkCmdBindPipeline;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets;
    PFN_vkCmdPushConstants vkCmdPushConstants;
    PFN_vkCmdDispatch vkCmdDispatch;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer;
    PFN_vkCmdFillBuffer vkCmdFillBuffer;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier;
    PFN_vkCreateFence vkCreateFence;
    PFN_vkDestroyFence vkDestroyFence;
    PFN_vkResetFences vkResetFences;
    PFN_vkWaitForFences vkWaitForFences;
    PFN_vkQueueSubmit vkQueueSubmit;
} VkFns;

typedef struct VkGlobal {
    pthread_mutex_t mu;
    int initialized;
    int available;
    VkFns fn;
    VkInstance instance;
    VkPhysicalDevice phys;
    uint32_t queue_family;
    VkDevice device;
    VkQueue queue;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;
    int32_t vram_mb;
    int32_t has_f64;
    VkShaderModule shader;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pipe_layout;
    VkPipelineCache pipe_cache;
    VkPipeline pipe_exact_f64;
    VkPipeline pipe_spec_fp32;
} VkGlobal;

static VkGlobal g_vk = { .mu = PTHREAD_MUTEX_INITIALIZER };

typedef struct VkBuf {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
    void* mapped;
} VkBuf;

typedef struct CtVkContext {
    CtGenConfigDesc h_cfg_copy;
    uint32_t max_batch;
    int32_t height;
    int32_t layers;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkDescriptorPool desc_pool;
    VkDescriptorSet desc_set;

    VkBuf b_cfg;
    VkBuf b_coords;
    VkBuf b_voxels_dev;
    VkBuf b_packed_dev;
    VkBuf b_packed_host;
    VkBuf b_biomes_dev;
    VkBuf b_biomes_host;
    VkBuf b_max_ne_dev;
    VkBuf b_max_ne_host;
    VkBuf b_scratch_dev;
    VkBuf b_stats_dev;
    VkBuf b_stats_host;
    VkBuf b_depth_dev;

    CtSpecStats last_stats;
} CtVkContext;

typedef struct VkPushArgs {
    uint64_t seed;
    uint32_t count;
    uint32_t pad0;
} VkPushArgs;

static int str_icontains(const char* hay, const char* needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nlen = strlen(needle);
    for (const char* p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nlen) return 1;
    }
    return 0;
}

static int find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred, uint32_t* out_idx) {
    for (uint32_t i = 0; i < g_vk.mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((g_vk.mem_props.memoryTypes[i].propertyFlags & (required | preferred)) == (required | preferred))) {
            *out_idx = i;
            return 1;
        }
    }
    for (uint32_t i = 0; i < g_vk.mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((g_vk.mem_props.memoryTypes[i].propertyFlags & required) == required)) {
            *out_idx = i;
            return 1;
        }
    }
    return 0;
}

static int vk_buf_create(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref, int map_host, VkBuf* out) {
    memset(out, 0, sizeof(*out));
    if (size == 0) size = 16;
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (g_vk.fn.vkCreateBuffer(g_vk.device, &bi, NULL, &out->buf) != VK_SUCCESS) return 0;
    VkMemoryRequirements mr;
    g_vk.fn.vkGetBufferMemoryRequirements(g_vk.device, out->buf, &mr);
    uint32_t mt = 0;
    if (!find_memory_type(mr.memoryTypeBits, req, pref, &mt)) {
        g_vk.fn.vkDestroyBuffer(g_vk.device, out->buf, NULL);
        out->buf = VK_NULL_HANDLE;
        return 0;
    }
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    if (g_vk.fn.vkAllocateMemory(g_vk.device, &ai, NULL, &out->mem) != VK_SUCCESS) {
        g_vk.fn.vkDestroyBuffer(g_vk.device, out->buf, NULL);
        out->buf = VK_NULL_HANDLE;
        return 0;
    }
    if (g_vk.fn.vkBindBufferMemory(g_vk.device, out->buf, out->mem, 0) != VK_SUCCESS) {
        g_vk.fn.vkFreeMemory(g_vk.device, out->mem, NULL);
        g_vk.fn.vkDestroyBuffer(g_vk.device, out->buf, NULL);
        memset(out, 0, sizeof(*out));
        return 0;
    }
    out->size = size;
    if (map_host) {
        if (g_vk.fn.vkMapMemory(g_vk.device, out->mem, 0, size, 0, &out->mapped) != VK_SUCCESS) {
            g_vk.fn.vkFreeMemory(g_vk.device, out->mem, NULL);
            g_vk.fn.vkDestroyBuffer(g_vk.device, out->buf, NULL);
            memset(out, 0, sizeof(*out));
            return 0;
        }
    }
    return 1;
}

static void vk_buf_destroy(VkBuf* b) {
    if (b->mapped && b->mem) g_vk.fn.vkUnmapMemory(g_vk.device, b->mem);
    if (b->buf) g_vk.fn.vkDestroyBuffer(g_vk.device, b->buf, NULL);
    if (b->mem) g_vk.fn.vkFreeMemory(g_vk.device, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

#define LOAD_VK_INST(name) do { \
    g_vk.fn.name = (PFN_##name)g_vk.fn.vkGetInstanceProcAddr(g_vk.instance, #name); \
    if (!g_vk.fn.name) return 0; \
} while (0)

static int score_physical_device(VkPhysicalDevice dev, const char* filter, uint32_t idx, uint32_t* out_qf, VkPhysicalDeviceProperties* out_props, int32_t* out_vram) {
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceFeatures feats;
    g_vk.fn.vkGetPhysicalDeviceProperties(dev, &props);
    g_vk.fn.vkGetPhysicalDeviceFeatures(dev, &feats);
    if (!feats.shaderFloat64 || !feats.shaderInt64) return -1;

    uint32_t qcount = 0;
    g_vk.fn.vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, NULL);
    if (qcount == 0 || qcount > 64) return -1;
    VkQueueFamilyProperties qps[64];
    g_vk.fn.vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, qps);
    int found_q = -1;
    for (uint32_t i = 0; i < qcount; ++i) {
        if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            // Prefer dedicated compute queue if available, else first compute-capable queue
            if (found_q < 0 || !(qps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                found_q = (int)i;
            }
        }
    }
    if (found_q < 0) return -1;

    VkPhysicalDeviceMemoryProperties mp;
    g_vk.fn.vkGetPhysicalDeviceMemoryProperties(dev, &mp);
    uint64_t dev_bytes = 0;
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
        if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            if (mp.memoryHeaps[i].size > dev_bytes) dev_bytes = mp.memoryHeaps[i].size;
        }
    }
    int32_t vram = (int32_t)(dev_bytes / (1024ULL * 1024ULL));

    if (filter && filter[0] && strcmp(filter, "auto") != 0) {
        int matched = 0;
        char idx_s[16];
        snprintf(idx_s, sizeof(idx_s), "%u", idx);
        if (strcmp(filter, idx_s) == 0) matched = 1;
        else if (strcmp(filter, "nvidia") == 0 && props.vendorID == 0x10DEu) matched = 1;
        else if (strcmp(filter, "amd") == 0 && props.vendorID == 0x1002u) matched = 1;
        else if (strcmp(filter, "intel") == 0 && props.vendorID == 0x8086u) matched = 1;
        else if ((strcmp(filter, "cpu") == 0 || strcmp(filter, "llvmpipe") == 0) && props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) matched = 1;
        else if (str_icontains(props.deviceName, filter)) matched = 1;
        if (!matched) return -1;
    }

    int score = 10;
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 1000;
    else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 500;
    else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 200;
    else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 50;
    score += (vram > 65536 ? 65536 : vram) / 64;

    *out_qf = (uint32_t)found_q;
    *out_props = props;
    *out_vram = vram;
    return score;
}

static int vk_init_once_locked(void) {
    if (g_vk.initialized) return g_vk.available;
    g_vk.initialized = 1;
    g_vk.available = 0;

    const char* dis = getenv("CHUNK_TURBO_DISABLE_VULKAN");
    if (dis && dis[0] == '1') return 0;

    g_vk.fn.lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_vk.fn.lib) g_vk.fn.lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_vk.fn.lib) return 0;

    g_vk.fn.vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(g_vk.fn.lib, "vkGetInstanceProcAddr");
    if (!g_vk.fn.vkGetInstanceProcAddr) return 0;
    g_vk.fn.vkCreateInstance = (PFN_vkCreateInstance)g_vk.fn.vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    if (!g_vk.fn.vkCreateInstance) return 0;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "ChunkTurbo",
        .applicationVersion = 1,
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (g_vk.fn.vkCreateInstance(&ici, NULL, &g_vk.instance) != VK_SUCCESS) return 0;

    LOAD_VK_INST(vkDestroyInstance);
    LOAD_VK_INST(vkEnumeratePhysicalDevices);
    LOAD_VK_INST(vkGetPhysicalDeviceProperties);
    LOAD_VK_INST(vkGetPhysicalDeviceFeatures);
    LOAD_VK_INST(vkGetPhysicalDeviceMemoryProperties);
    LOAD_VK_INST(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_VK_INST(vkCreateDevice);
    LOAD_VK_INST(vkDestroyDevice);
    LOAD_VK_INST(vkGetDeviceQueue);
    LOAD_VK_INST(vkCreateBuffer);
    LOAD_VK_INST(vkDestroyBuffer);
    LOAD_VK_INST(vkGetBufferMemoryRequirements);
    LOAD_VK_INST(vkAllocateMemory);
    LOAD_VK_INST(vkFreeMemory);
    LOAD_VK_INST(vkBindBufferMemory);
    LOAD_VK_INST(vkMapMemory);
    LOAD_VK_INST(vkUnmapMemory);
    LOAD_VK_INST(vkCreateShaderModule);
    LOAD_VK_INST(vkDestroyShaderModule);
    LOAD_VK_INST(vkCreateDescriptorSetLayout);
    LOAD_VK_INST(vkDestroyDescriptorSetLayout);
    LOAD_VK_INST(vkCreatePipelineLayout);
    LOAD_VK_INST(vkDestroyPipelineLayout);
    LOAD_VK_INST(vkCreatePipelineCache);
    LOAD_VK_INST(vkDestroyPipelineCache);
    LOAD_VK_INST(vkGetPipelineCacheData);
    LOAD_VK_INST(vkCreateComputePipelines);
    LOAD_VK_INST(vkDestroyPipeline);
    LOAD_VK_INST(vkCreateDescriptorPool);
    LOAD_VK_INST(vkDestroyDescriptorPool);
    LOAD_VK_INST(vkAllocateDescriptorSets);
    LOAD_VK_INST(vkUpdateDescriptorSets);
    LOAD_VK_INST(vkCreateCommandPool);
    LOAD_VK_INST(vkDestroyCommandPool);
    LOAD_VK_INST(vkAllocateCommandBuffers);
    LOAD_VK_INST(vkResetCommandBuffer);
    LOAD_VK_INST(vkBeginCommandBuffer);
    LOAD_VK_INST(vkEndCommandBuffer);
    LOAD_VK_INST(vkCmdBindPipeline);
    LOAD_VK_INST(vkCmdBindDescriptorSets);
    LOAD_VK_INST(vkCmdPushConstants);
    LOAD_VK_INST(vkCmdDispatch);
    LOAD_VK_INST(vkCmdCopyBuffer);
    LOAD_VK_INST(vkCmdFillBuffer);
    LOAD_VK_INST(vkCmdPipelineBarrier);
    LOAD_VK_INST(vkCreateFence);
    LOAD_VK_INST(vkDestroyFence);
    LOAD_VK_INST(vkResetFences);
    LOAD_VK_INST(vkWaitForFences);
    LOAD_VK_INST(vkQueueSubmit);

    uint32_t dcount = 0;
    if (g_vk.fn.vkEnumeratePhysicalDevices(g_vk.instance, &dcount, NULL) != VK_SUCCESS || dcount == 0) return 0;
    if (dcount > 32) dcount = 32;
    VkPhysicalDevice devs[32];
    if (g_vk.fn.vkEnumeratePhysicalDevices(g_vk.instance, &dcount, devs) != VK_SUCCESS) return 0;

    const char* filter = getenv("CHUNK_TURBO_VULKAN_DEVICE");
    int best_score = -1;
    for (uint32_t i = 0; i < dcount; ++i) {
        uint32_t qf = 0;
        VkPhysicalDeviceProperties props;
        int32_t vram = 0;
        int sc = score_physical_device(devs[i], filter, i, &qf, &props, &vram);
        if (sc > best_score) {
            best_score = sc;
            g_vk.phys = devs[i];
            g_vk.queue_family = qf;
            g_vk.props = props;
            g_vk.vram_mb = vram;
            g_vk.has_f64 = 1;
        }
    }
    if (best_score < 0) return 0;

    g_vk.fn.vkGetPhysicalDeviceMemoryProperties(g_vk.phys, &g_vk.mem_props);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = g_vk.queue_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceFeatures en_feats = {0};
    en_feats.shaderFloat64 = VK_TRUE;
    en_feats.shaderInt64 = VK_TRUE;
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .pEnabledFeatures = &en_feats,
    };
    if (g_vk.fn.vkCreateDevice(g_vk.phys, &dci, NULL, &g_vk.device) != VK_SUCCESS) return 0;
    g_vk.fn.vkGetDeviceQueue(g_vk.device, g_vk.queue_family, 0, &g_vk.queue);

    // Shader module
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)CT_VK_TERRAIN_SPV_WORDS * sizeof(uint32_t),
        .pCode = CT_VK_TERRAIN_SPV,
    };
    if (g_vk.fn.vkCreateShaderModule(g_vk.device, &smci, NULL, &g_vk.shader) != VK_SUCCESS) return 0;

    // 9 storage buffer bindings
    VkDescriptorSetLayoutBinding bindings[9];
    for (uint32_t i = 0; i < 9; ++i) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 9,
        .pBindings = bindings,
    };
    if (g_vk.fn.vkCreateDescriptorSetLayout(g_vk.device, &dslci, NULL, &g_vk.dsl) != VK_SUCCESS) return 0;

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(VkPushArgs),
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &g_vk.dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    if (g_vk.fn.vkCreatePipelineLayout(g_vk.device, &plci, NULL, &g_vk.pipe_layout) != VK_SUCCESS) return 0;

    // Optional persistent VkPipelineCache so cold Vulkan shader compilation only happens once!
    char cache_path[512] = {0};
    void* cache_in = NULL;
    size_t cache_in_sz = 0;
    const char* no_cache = getenv("CHUNK_TURBO_NO_PIPELINE_CACHE");
    if (!(no_cache && no_cache[0] == '1')) {
        const char* xdg = getenv("XDG_CACHE_HOME");
        const char* home = getenv("HOME");
        char cache_dir[384] = {0};
        if (xdg && xdg[0]) {
            snprintf(cache_dir, sizeof(cache_dir), "%s/chunk-turbo", xdg);
        } else if (home && home[0]) {
            snprintf(cache_dir, sizeof(cache_dir), "%s/.cache/chunk-turbo", home);
        }
        if (cache_dir[0]) {
            // Compute simple FNV-1a hash of embedded SPIR-V words so cache invalidates automatically on shader edits.
            uint64_t sh = 14695981039346656037ULL;
            for (uint32_t wi = 0; wi < CT_VK_TERRAIN_SPV_WORDS; ++wi) {
                sh ^= (uint64_t)CT_VK_TERRAIN_SPV[wi];
                sh *= 1099511628211ULL;
            }
            snprintf(
                cache_path, sizeof(cache_path),
                "%s/vk_pc_%04x_%04x_%08x_%016llx.bin",
                cache_dir,
                (unsigned)g_vk.props.vendorID,
                (unsigned)g_vk.props.deviceID,
                (unsigned)g_vk.props.driverVersion,
                (unsigned long long)sh
            );
            FILE* f = fopen(cache_path, "rb");
            if (f) {
                if (fseek(f, 0, SEEK_END) == 0) {
                    long sz = ftell(f);
                    if (sz > 0 && sz <= (32L * 1024L * 1024L)) {
                        rewind(f);
                        cache_in = malloc((size_t)sz);
                        if (cache_in && fread(cache_in, 1, (size_t)sz, f) == (size_t)sz) {
                            cache_in_sz = (size_t)sz;
                        } else {
                            free(cache_in); cache_in = NULL;
                        }
                    }
                }
                fclose(f);
            }
        }
    }

    VkPipelineCacheCreateInfo pcci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        .initialDataSize = cache_in_sz,
        .pInitialData = cache_in,
    };
    g_vk.pipe_cache = VK_NULL_HANDLE;
    (void)g_vk.fn.vkCreatePipelineCache(g_vk.device, &pcci, NULL, &g_vk.pipe_cache);
    free(cache_in);

    // Create 2 specialized compute pipelines: SPEC_MODE=0 (Exact FP64) and SPEC_MODE=1 (Spec FP32 -> FP64)
    VkSpecializationMapEntry sme = { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) };
    uint32_t mode0 = 0u, mode1 = 1u;
    VkSpecializationInfo si0 = { .mapEntryCount = 1, .pMapEntries = &sme, .dataSize = sizeof(uint32_t), .pData = &mode0 };
    VkSpecializationInfo si1 = { .mapEntryCount = 1, .pMapEntries = &sme, .dataSize = sizeof(uint32_t), .pData = &mode1 };

    VkComputePipelineCreateInfo cpci[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = g_vk.shader,
                .pName = "main",
                .pSpecializationInfo = &si0,
            },
            .layout = g_vk.pipe_layout,
        },
        {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = g_vk.shader,
                .pName = "main",
                .pSpecializationInfo = &si1,
            },
            .layout = g_vk.pipe_layout,
        },
    };
    VkPipeline pipes[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    if (g_vk.fn.vkCreateComputePipelines(g_vk.device, g_vk.pipe_cache, 2, cpci, NULL, pipes) != VK_SUCCESS) return 0;
    g_vk.pipe_exact_f64 = pipes[0];
    g_vk.pipe_spec_fp32 = pipes[1];

    // Save updated pipeline cache back to disk atomically (temp file + rename) on first miss.
    if (g_vk.pipe_cache != VK_NULL_HANDLE && cache_path[0] && cache_in_sz == 0) {
        size_t out_sz = 0;
        if (g_vk.fn.vkGetPipelineCacheData(g_vk.device, g_vk.pipe_cache, &out_sz, NULL) == VK_SUCCESS
            && out_sz > 0 && out_sz <= (32u * 1024u * 1024u)) {
            void* out_buf = malloc(out_sz);
            if (out_buf && g_vk.fn.vkGetPipelineCacheData(g_vk.device, g_vk.pipe_cache, &out_sz, out_buf) == VK_SUCCESS) {
                // Ensure parent dir exists
                char dir_copy[512];
                snprintf(dir_copy, sizeof(dir_copy), "%s", cache_path);
                char* slash = strrchr(dir_copy, '/');
                if (slash) {
                    *slash = '\0';
                    char* parent = strrchr(dir_copy, '/');
                    if (parent) { *parent = '\0'; mkdir(dir_copy, 0755); *parent = '/'; }
                    mkdir(dir_copy, 0755);
                }
                char tmp_path[560];
                snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", cache_path, (int)getpid());
                FILE* wf = fopen(tmp_path, "wb");
                if (wf) {
                    if (fwrite(out_buf, 1, out_sz, wf) == out_sz && fclose(wf) == 0) {
                        rename(tmp_path, cache_path);
                    } else {
                        fclose(wf);
                        remove(tmp_path);
                    }
                }
            }
            free(out_buf);
        }
    }

    g_vk.available = 1;
    return 1;
}

static int vk_ensure_init(void) {
    pthread_mutex_lock(&g_vk.mu);
    int ok = vk_init_once_locked();
    pthread_mutex_unlock(&g_vk.mu);
    return ok;
}

static void pack_normal_noise(const CtNormalNoiseDesc* src, CtVkNormalNoiseDesc* dst) {
    dst->value_factor = src->value_factor;
    dst->first_count = src->first_count;
    dst->second_count = src->second_count;
    for (int i = 0; i < CT_MAX_OCTAVES; ++i) {
        dst->first[i].freq = src->first[i].freq;
        dst->first[i].weight = src->first[i].weight;
        dst->first[i].amp = src->first[i].amp;
        dst->first[i].perlin.xo = src->first[i].perlin.xo;
        dst->first[i].perlin.yo = src->first[i].perlin.yo;
        dst->first[i].perlin.zo = src->first[i].perlin.zo;
        dst->first[i].perlin.offsets_2d_finite = src->first[i].perlin.offsets_2d_finite;
        dst->first[i].perlin.offsets_3d_finite = src->first[i].perlin.offsets_3d_finite;
        for (int p = 0; p < 512; ++p) dst->first[i].perlin.perm512[p] = (uint32_t)src->first[i].perlin.perm512[p];

        dst->second[i].freq = src->second[i].freq;
        dst->second[i].weight = src->second[i].weight;
        dst->second[i].amp = src->second[i].amp;
        dst->second[i].perlin.xo = src->second[i].perlin.xo;
        dst->second[i].perlin.yo = src->second[i].perlin.yo;
        dst->second[i].perlin.zo = src->second[i].perlin.zo;
        dst->second[i].perlin.offsets_2d_finite = src->second[i].perlin.offsets_2d_finite;
        dst->second[i].perlin.offsets_3d_finite = src->second[i].perlin.offsets_3d_finite;
        for (int p = 0; p < 512; ++p) dst->second[i].perlin.perm512[p] = (uint32_t)src->second[i].perlin.perm512[p];
    }
}

static void pack_config_buf(const CtGenConfigDesc* src, CtVkConfigBuf* dst) {
    memset(dst, 0, sizeof(*dst));
    dst->min_y = src->min_y;
    dst->height = src->height;
    dst->sea_level = src->sea_level;
    dst->stone_state = src->stone_state;
    dst->deepslate_state = src->deepslate_state;
    dst->water_state = src->water_state;
    dst->bedrock_state = src->bedrock_state;
    dst->air_state = src->air_state;
    dst->cave_thresh = src->cave_thresh;
    dst->density_valid = src->density_valid;
    dst->density_root = src->density_root;
    dst->node_count = src->node_count;
    dst->noise_count = src->noise_count;
    dst->spline_count = src->spline_count;
    dst->xz_op_count = src->xz_op_count;
    dst->y_op_count = src->y_op_count;
    dst->xyz_op_count = src->xyz_op_count;
    dst->biome_target_count = src->biome_target_count;
    dst->default_biome = (uint32_t)src->default_biome;
    dst->biomes_depth_invariant = (uint32_t)src->biomes_depth_invariant;
    dst->needs_depth_below = (uint32_t)src->needs_depth_below;
    dst->needs_surface_noise = (uint32_t)src->needs_surface_noise;
    dst->has_depth_cap = (uint32_t)src->has_depth_cap;
    dst->max_depth_above = src->max_depth_above;
    dst->surface_rule_count = src->surface_rule_count;
    dst->surface_root_count = src->surface_root_count;
    dst->compact_palette_len = src->compact_palette_len;
    memcpy(dst->compact_palette, src->compact_palette, sizeof(dst->compact_palette));
    for (uint32_t i = 0; i < CT_MAX_DENSITY_NODES; ++i) {
        dst->nodes[i].op = src->nodes[i].op;
        dst->nodes[i].a = src->nodes[i].a;
        dst->nodes[i].b = src->nodes[i].b;
        dst->nodes[i].c = src->nodes[i].c;
        dst->nodes[i].aux = src->nodes[i].aux;
        dst->nodes[i].dep = (uint32_t)src->nodes[i].dep;
        dst->nodes[i].p0 = src->nodes[i].p0;
        dst->nodes[i].p1 = src->nodes[i].p1;
        dst->nodes[i].p2 = src->nodes[i].p2;
        dst->nodes[i].p3 = src->nodes[i].p3;
        dst->nodes[i].const_val = src->nodes[i].const_val;
        dst->nodes[i].op_lo = 0.0;
        dst->nodes[i].op_hi = 0.0;
    }
    memcpy(dst->xz_ops, src->xz_ops, sizeof(dst->xz_ops));
    memcpy(dst->y_ops, src->y_ops, sizeof(dst->y_ops));
    memcpy(dst->xyz_ops, src->xyz_ops, sizeof(dst->xyz_ops));
    for (uint32_t i = 0; i < src->noise_count && i < CT_MAX_NOISES; ++i) {
        pack_normal_noise(&src->noises[i], &dst->noises[i]);
    }
    pack_normal_noise(&src->cave_noise, &dst->cave_noise);
    for (uint32_t i = 0; i < src->spline_count && i < CT_MAX_SPLINES; ++i) {
        dst->splines[i].count = src->splines[i].count;
        for (uint32_t k = 0; k < src->splines[i].count && k < CT_MAX_SPLINE_KNOTS; ++k) {
            dst->splines[i].knots[k].loc = src->splines[i].knots[k].loc;
            dst->splines[i].knots[k].val = src->splines[i].knots[k].val;
            dst->splines[i].knots[k].deriv = src->splines[i].knots[k].deriv;
        }
    }
    for (uint32_t i = 0; i < src->biome_target_count && i < CT_MAX_BIOME_TARGETS; ++i) {
        dst->biome_targets[i].temp_min = src->biome_targets[i].temp_min;
        dst->biome_targets[i].temp_max = src->biome_targets[i].temp_max;
        dst->biome_targets[i].humid_min = src->biome_targets[i].humid_min;
        dst->biome_targets[i].humid_max = src->biome_targets[i].humid_max;
        dst->biome_targets[i].cont_min = src->biome_targets[i].cont_min;
        dst->biome_targets[i].cont_max = src->biome_targets[i].cont_max;
        dst->biome_targets[i].erosion_min = src->biome_targets[i].erosion_min;
        dst->biome_targets[i].erosion_max = src->biome_targets[i].erosion_max;
        dst->biome_targets[i].depth_min = src->biome_targets[i].depth_min;
        dst->biome_targets[i].depth_max = src->biome_targets[i].depth_max;
        dst->biome_targets[i].weird_min = src->biome_targets[i].weird_min;
        dst->biome_targets[i].weird_max = src->biome_targets[i].weird_max;
        int64_t off = (int64_t)src->biome_targets[i].offset;
        dst->biome_targets[i].offset_sq = off * off;
        dst->biome_targets[i].biome_id = (uint32_t)src->biome_targets[i].biome_id;
    }
    for (uint32_t i = 0; i < src->surface_rule_count && i < CT_MAX_SURFACE_RULES; ++i) {
        dst->surface_rules[i].kind = src->surface_rules[i].tag;
        dst->surface_rules[i].i_param = src->surface_rules[i].i_param;
        dst->surface_rules[i].u_param = src->surface_rules[i].u_param;
        dst->surface_rules[i].then_rule = src->surface_rules[i].then_rule;
        dst->surface_rules[i].min_noise = src->surface_rules[i].min_noise;
        dst->surface_rules[i].max_noise = src->surface_rules[i].max_noise;
    }
    memcpy(dst->surface_roots, src->surface_roots, sizeof(dst->surface_roots));
}

int32_t ct_vk_abi_version(void) { return CT_VK_ABI_VERSION; }

int32_t ct_vk_available(void) { return vk_ensure_init(); }

int32_t ct_vk_device_info(
    uint8_t* name_buf,
    size_t name_cap,
    uint32_t* out_vendor_id,
    uint32_t* out_device_type,
    int32_t* out_vram_mb,
    int32_t* out_has_f64
) {
    if (!vk_ensure_init()) return 0;
    if (name_buf && name_cap > 0) {
        size_t len = strlen(g_vk.props.deviceName);
        if (len >= name_cap) len = name_cap - 1;
        memcpy(name_buf, g_vk.props.deviceName, len);
        name_buf[len] = '\0';
    }
    if (out_vendor_id) *out_vendor_id = g_vk.props.vendorID;
    if (out_device_type) *out_device_type = (uint32_t)g_vk.props.deviceType;
    if (out_vram_mb) *out_vram_mb = g_vk.vram_mb;
    if (out_has_f64) *out_has_f64 = g_vk.has_f64;
    return 1;
}

uint64_t ct_vk_config_create(const CtGenConfigDesc* cfg, uint32_t max_batch_chunks) {
    if (!vk_ensure_init() || !cfg || max_batch_chunks == 0u || cfg->height <= 0) return 0ULL;
    CtVkContext* ctx = (CtVkContext*)calloc(1, sizeof(CtVkContext));
    if (!ctx) return 0ULL;
    ctx->h_cfg_copy = *cfg;
    ctx->max_batch = max_batch_chunks;
    ctx->height = cfg->height;
    ctx->layers = (cfg->height + 3) >> 2;

    VkDeviceSize cfg_sz   = sizeof(CtVkConfigBuf);
    VkDeviceSize crd_sz   = (VkDeviceSize)max_batch_chunks * 2ULL * sizeof(int32_t);
    VkDeviceSize vox_sz   = (VkDeviceSize)max_batch_chunks * (VkDeviceSize)ctx->height * 256ULL * sizeof(uint32_t);
    VkDeviceSize pack_sz  = (VkDeviceSize)max_batch_chunks * (VkDeviceSize)ctx->height * 256ULL; // u8 packed in u32
    VkDeviceSize bio_sz   = (VkDeviceSize)max_batch_chunks * (VkDeviceSize)ctx->layers * 16ULL * sizeof(uint32_t);
    VkDeviceSize mne_sz   = (VkDeviceSize)max_batch_chunks * sizeof(int32_t);
    VkDeviceSize scr_sz   = (VkDeviceSize)max_batch_chunks * 250ULL * CT_MAX_DENSITY_NODES * sizeof(double);
    VkDeviceSize stat_sz  = 4ULL * sizeof(uint32_t);
    VkDeviceSize dep_sz   = cfg->needs_depth_below ? vox_sz : 16ULL;

    VkMemoryPropertyFlags host_vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryPropertyFlags dev_loc  = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    int ok = 1;
    // Place `b_cfg` in pure DEVICE_LOCAL VRAM (uploaded once via temporary staging buffer)
    // so perm512 lookups hit GPU L1/L2/VRAM instead of PCIe system RAM!
    VkBuf b_cfg_stage = {0};
    ok = ok && vk_buf_create(cfg_sz,  VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_vis, 0, 1, &b_cfg_stage);
    ok = ok && vk_buf_create(cfg_sz,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dev_loc, 0, 0, &ctx->b_cfg);
    ok = ok && vk_buf_create(crd_sz,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, dev_loc, 1, &ctx->b_coords);
    ok = ok && vk_buf_create(vox_sz,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_loc, 0, 0, &ctx->b_voxels_dev);
    ok = ok && vk_buf_create(pack_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, dev_loc, 0, 0, &ctx->b_packed_dev);
    ok = ok && vk_buf_create(pack_sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_vis, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1, &ctx->b_packed_host);
    ok = ok && vk_buf_create(bio_sz,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, dev_loc, 0, 0, &ctx->b_biomes_dev);
    ok = ok && vk_buf_create(bio_sz,  VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_vis, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1, &ctx->b_biomes_host);
    ok = ok && vk_buf_create(mne_sz,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, dev_loc, 0, 0, &ctx->b_max_ne_dev);
    ok = ok && vk_buf_create(mne_sz,  VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_vis, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1, &ctx->b_max_ne_host);
    ok = ok && vk_buf_create(scr_sz,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_loc, 0, 0, &ctx->b_scratch_dev);
    ok = ok && vk_buf_create(stat_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dev_loc, 0, 0, &ctx->b_stats_dev);
    ok = ok && vk_buf_create(stat_sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_vis, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1, &ctx->b_stats_host);
    ok = ok && vk_buf_create(dep_sz,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_loc, 0, 0, &ctx->b_depth_dev);
    if (!ok) {
        vk_buf_destroy(&b_cfg_stage);
        ct_vk_config_destroy((uint64_t)(uintptr_t)ctx);
        return 0ULL;
    }

    pack_config_buf(cfg, (CtVkConfigBuf*)b_cfg_stage.mapped);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = g_vk.queue_family,
    };
    if (g_vk.fn.vkCreateCommandPool(g_vk.device, &cpci, NULL, &ctx->cmd_pool) != VK_SUCCESS) {
        vk_buf_destroy(&b_cfg_stage);
        ct_vk_config_destroy((uint64_t)(uintptr_t)ctx); return 0ULL;
    }
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (g_vk.fn.vkAllocateCommandBuffers(g_vk.device, &cbai, &ctx->cmd) != VK_SUCCESS) {
        vk_buf_destroy(&b_cfg_stage);
        ct_vk_config_destroy((uint64_t)(uintptr_t)ctx); return 0ULL;
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (g_vk.fn.vkCreateFence(g_vk.device, &fci, NULL, &ctx->fence) != VK_SUCCESS) {
        vk_buf_destroy(&b_cfg_stage);
        ct_vk_config_destroy((uint64_t)(uintptr_t)ctx); return 0ULL;
    }

    // One-time DMA upload of CtVkConfigBuf into DEVICE_LOCAL VRAM!
    VkCommandBufferBeginInfo ucbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    int up_ok = 0;
    if (g_vk.fn.vkBeginCommandBuffer(ctx->cmd, &ucbi) == VK_SUCCESS) {
        VkBufferCopy c_cfg = { 0, 0, cfg_sz };
        g_vk.fn.vkCmdCopyBuffer(ctx->cmd, b_cfg_stage.buf, ctx->b_cfg.buf, 1, &c_cfg);
        if (g_vk.fn.vkEndCommandBuffer(ctx->cmd) == VK_SUCCESS) {
            pthread_mutex_lock(&g_vk.mu);
            VkSubmitInfo usi = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd };
            if (g_vk.fn.vkQueueSubmit(g_vk.queue, 1, &usi, ctx->fence) == VK_SUCCESS &&
                g_vk.fn.vkWaitForFences(g_vk.device, 1, &ctx->fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
                up_ok = 1;
            }
            pthread_mutex_unlock(&g_vk.mu);
        }
    }
    vk_buf_destroy(&b_cfg_stage);
    if (!up_ok) {
        ct_vk_config_destroy((uint64_t)(uintptr_t)ctx); return 0ULL;
    }

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 9 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    if (g_vk.fn.vkCreateDescriptorPool(g_vk.device, &dpci, NULL, &ctx->desc_pool) != VK_SUCCESS) {
        ct_vk_config_destroy((uint64_t)(uintptr_t)ctx); return 0ULL;
    }
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = ctx->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &g_vk.dsl,
    };
    if (g_vk.fn.vkAllocateDescriptorSets(g_vk.device, &dsai, &ctx->desc_set) != VK_SUCCESS) {
        ct_vk_config_destroy((uint64_t)(uintptr_t)ctx); return 0ULL;
    }

    VkDescriptorBufferInfo dbis[9] = {
        { ctx->b_cfg.buf,          0, VK_WHOLE_SIZE },
        { ctx->b_coords.buf,       0, VK_WHOLE_SIZE },
        { ctx->b_voxels_dev.buf,   0, VK_WHOLE_SIZE },
        { ctx->b_packed_dev.buf,   0, VK_WHOLE_SIZE },
        { ctx->b_biomes_dev.buf,   0, VK_WHOLE_SIZE },
        { ctx->b_max_ne_dev.buf,   0, VK_WHOLE_SIZE },
        { ctx->b_scratch_dev.buf,  0, VK_WHOLE_SIZE },
        { ctx->b_stats_dev.buf,    0, VK_WHOLE_SIZE },
        { ctx->b_depth_dev.buf,    0, VK_WHOLE_SIZE },
    };
    VkWriteDescriptorSet writes[9];
    for (uint32_t i = 0; i < 9; ++i) {
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ctx->desc_set,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbis[i],
        };
    }
    g_vk.fn.vkUpdateDescriptorSets(g_vk.device, 9, writes, 0, NULL);

    return (uint64_t)(uintptr_t)ctx;
}

void ct_vk_config_destroy(uint64_t handle) {
    if (handle == 0ULL) return;
    CtVkContext* ctx = (CtVkContext*)(uintptr_t)handle;
    if (ctx->fence) g_vk.fn.vkDestroyFence(g_vk.device, ctx->fence, NULL);
    if (ctx->desc_pool) g_vk.fn.vkDestroyDescriptorPool(g_vk.device, ctx->desc_pool, NULL);
    if (ctx->cmd_pool) g_vk.fn.vkDestroyCommandPool(g_vk.device, ctx->cmd_pool, NULL);
    vk_buf_destroy(&ctx->b_cfg);
    vk_buf_destroy(&ctx->b_coords);
    vk_buf_destroy(&ctx->b_voxels_dev);
    vk_buf_destroy(&ctx->b_packed_dev);
    vk_buf_destroy(&ctx->b_packed_host);
    vk_buf_destroy(&ctx->b_biomes_dev);
    vk_buf_destroy(&ctx->b_biomes_host);
    vk_buf_destroy(&ctx->b_max_ne_dev);
    vk_buf_destroy(&ctx->b_max_ne_host);
    vk_buf_destroy(&ctx->b_scratch_dev);
    vk_buf_destroy(&ctx->b_stats_dev);
    vk_buf_destroy(&ctx->b_stats_host);
    vk_buf_destroy(&ctx->b_depth_dev);
    free(ctx);
}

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
) {
    if (handle == 0ULL || !coords_xz || count == 0u) return -1;
    CtVkContext* ctx = (CtVkContext*)(uintptr_t)handle;
    if (count > ctx->max_batch || ctx->h_cfg_copy.compact_palette_len == 0u) return -2;
    if (mode != CT_VK_MODE_EXACT_F64 && mode != CT_VK_MODE_SPEC_FP32) return -3;

    memcpy(ctx->b_coords.mapped, coords_xz, (size_t)count * 2ULL * sizeof(int32_t));

    if (g_vk.fn.vkResetCommandBuffer(ctx->cmd, 0) != VK_SUCCESS) return -4;
    VkCommandBufferBeginInfo cbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (g_vk.fn.vkBeginCommandBuffer(ctx->cmd, &cbi) != VK_SUCCESS) return -5;

    g_vk.fn.vkCmdFillBuffer(ctx->cmd, ctx->b_stats_dev.buf, 0, 16, 0u);
    VkMemoryBarrier pre_bar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    g_vk.fn.vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &pre_bar, 0, NULL, 0, NULL);

    VkPipeline pipe = (mode == CT_VK_MODE_SPEC_FP32) ? g_vk.pipe_spec_fp32 : g_vk.pipe_exact_f64;
    g_vk.fn.vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    g_vk.fn.vkCmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipe_layout, 0, 1, &ctx->desc_set, 0, NULL);
    VkPushArgs pa = { .seed = seed, .count = count, .pad0 = 0u };
    g_vk.fn.vkCmdPushConstants(ctx->cmd, g_vk.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pa), &pa);
    g_vk.fn.vkCmdDispatch(ctx->cmd, count, 1, 1);

    VkMemoryBarrier post_bar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    g_vk.fn.vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &post_bar, 0, NULL, 0, NULL);

    // Copy compact packed voxels (1 byte/voxel), biomes, max_ne, and stats to host staging
    VkDeviceSize pack_bytes = (VkDeviceSize)count * (VkDeviceSize)ctx->height * 256ULL;
    VkDeviceSize bio_bytes  = (VkDeviceSize)count * (VkDeviceSize)ctx->layers * 16ULL * sizeof(uint32_t);
    VkDeviceSize mne_bytes  = (VkDeviceSize)count * sizeof(int32_t);
    VkBufferCopy c_pack = { 0, 0, pack_bytes };
    VkBufferCopy c_bio  = { 0, 0, bio_bytes };
    VkBufferCopy c_mne  = { 0, 0, mne_bytes };
    VkBufferCopy c_stat = { 0, 0, 16 };
    g_vk.fn.vkCmdCopyBuffer(ctx->cmd, ctx->b_packed_dev.buf, ctx->b_packed_host.buf, 1, &c_pack);
    g_vk.fn.vkCmdCopyBuffer(ctx->cmd, ctx->b_biomes_dev.buf, ctx->b_biomes_host.buf, 1, &c_bio);
    g_vk.fn.vkCmdCopyBuffer(ctx->cmd, ctx->b_max_ne_dev.buf, ctx->b_max_ne_host.buf, 1, &c_mne);
    g_vk.fn.vkCmdCopyBuffer(ctx->cmd, ctx->b_stats_dev.buf,  ctx->b_stats_host.buf,  1, &c_stat);

    if (g_vk.fn.vkEndCommandBuffer(ctx->cmd) != VK_SUCCESS) return -6;

    pthread_mutex_lock(&g_vk.mu);
    if (g_vk.fn.vkResetFences(g_vk.device, 1, &ctx->fence) != VK_SUCCESS) { pthread_mutex_unlock(&g_vk.mu); return -7; }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &ctx->cmd,
    };
    if (g_vk.fn.vkQueueSubmit(g_vk.queue, 1, &si, ctx->fence) != VK_SUCCESS) { pthread_mutex_unlock(&g_vk.mu); return -8; }
    VkResult wr = g_vk.fn.vkWaitForFences(g_vk.device, 1, &ctx->fence, VK_TRUE, UINT64_MAX);
    pthread_mutex_unlock(&g_vk.mu);
    if (wr != VK_SUCCESS) return -9;

    const int32_t* mne = (const int32_t*)ctx->b_max_ne_host.mapped;
    int32_t bmax = -1;
    for (uint32_t i = 0; i < count; ++i) {
        if (mne[i] > bmax) bmax = mne[i];
    }
    int32_t packed_layers = (bmax >= 0) ? (bmax + 1) : 0;
    if (packed_layers > ctx->height) packed_layers = ctx->height;
    if (out_packed_layers) *out_packed_layers = packed_layers;

    const uint32_t* st = (const uint32_t*)ctx->b_stats_host.mapped;
    ctx->last_stats.density_spec_total   = (uint64_t)st[0];
    ctx->last_stats.density_fp64_refined = (uint64_t)st[1];
    ctx->last_stats.carve_spec_total     = (uint64_t)st[2];
    ctx->last_stats.carve_fp64_refined   = (uint64_t)st[3];

    if (out_max_ne) memcpy(out_max_ne, mne, (size_t)mne_bytes);
    if (out_biomes) {
        const uint32_t* bsrc = (const uint32_t*)ctx->b_biomes_host.mapped;
        size_t bn = (size_t)count * (size_t)ctx->layers * 16ULL;
        for (size_t i = 0; i < bn; ++i) out_biomes[i] = (uint16_t)bsrc[i];
    }
    if (out_voxels_u8 && packed_layers > 0) {
        const uint8_t* psrc = (const uint8_t*)ctx->b_packed_host.mapped;
        size_t chunk_stride = (size_t)ctx->height * 256ULL;
        size_t copy_len = (size_t)packed_layers * 256ULL;
        for (uint32_t i = 0; i < count; ++i) {
            memcpy(out_voxels_u8 + (size_t)i * copy_len, psrc + (size_t)i * chunk_stride, copy_len);
        }
    }
    return 0;
}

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
) {
    if (handle == 0ULL || !dst_voxels || !dst_biomes) return -1;
    CtVkContext* ctx = (CtVkContext*)(uintptr_t)handle;
    if (chunk_idx >= ctx->max_batch) return -2;

    uint32_t h = (uint32_t)ctx->height;
    size_t need_vox = (size_t)h * 256ULL;
    size_t need_bio = (size_t)ctx->layers * 16ULL;
    if (dst_voxels_len < need_vox || dst_biomes_len < need_bio) return -3;

    const int32_t* mne = (const int32_t*)ctx->b_max_ne_host.mapped;
    int32_t cmne = mne[chunk_idx];
    uint32_t chunk_layers = (cmne >= 0) ? (uint32_t)(cmne + 1) : 0u;
    if (chunk_layers > h) chunk_layers = h;
    if (packed_layers < chunk_layers) chunk_layers = packed_layers;

    const uint32_t* pal = ctx->h_cfg_copy.compact_palette;
    uint32_t air = ctx->h_cfg_copy.air_state;
    const uint8_t* src = ((const uint8_t*)ctx->b_packed_host.mapped) + (size_t)chunk_idx * (size_t)h * 256ULL;

    size_t active_vox = (size_t)chunk_layers * 256ULL;
    for (size_t i = 0; i < active_vox; ++i) {
        dst_voxels[i] = pal[src[i]];
    }

    uint32_t clear_end = prev_dirty_layers;
    if (clear_end > h) clear_end = h;
    if (clear_end > chunk_layers) {
        size_t clr_start = (size_t)chunk_layers * 256ULL;
        size_t clr_count = (size_t)(clear_end - chunk_layers) * 256ULL;
        if (air == 0u) {
            memset(dst_voxels + clr_start, 0, clr_count * sizeof(uint32_t));
        } else {
            for (size_t i = 0; i < clr_count; ++i) dst_voxels[clr_start + i] = air;
        }
    }

    const uint32_t* bsrc = ((const uint32_t*)ctx->b_biomes_host.mapped) + (size_t)chunk_idx * need_bio;
    for (size_t i = 0; i < need_bio; ++i) dst_biomes[i] = (uint16_t)bsrc[i];
    if (out_max_ne) *out_max_ne = cmne;
    return 0;
}

int32_t ct_vk_get_spec_stats(uint64_t handle, CtSpecStats* out_stats) {
    if (handle == 0ULL || !out_stats) return -1;
    CtVkContext* ctx = (CtVkContext*)(uintptr_t)handle;
    *out_stats = ctx->last_stats;
    return 0;
}
