#include "chunk_turbo_cuda.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// High-Throughput Full-Rate FP32 CUDA Kernel (~40 TFLOP/s on RTX 4070 Ti!)
// Compiled with --use_fast_math for maximum SM throughput (64x higher FP
// throughput than FP64 on Ada Lovelace GeForce!).
// ============================================================================

#define CT_SLAB_MIXED   0
#define CT_SLAB_ALL_POS 1
#define CT_SLAB_ALL_NEG 2

#define CT_WRAP_PERIOD_F   33554432.0f
#define CT_NORMAL_FACTOR_F 1.0181268882175227f
#define CT_SIGN_EPS_F      1.0e-5f
#define CT_INTERVAL_EPS_F  1.0e-5f

#define CT_GOLDEN_RATIO_64 0x9E3779B97F4A7C15ULL
#define CT_SILVER_RATIO_64 0x6A09E667F3BCC909ULL
#define CT_STAFFORD_MUL1   0xBF58476D1CE4E5B9ULL
#define CT_STAFFORD_MUL2   0x94D049BB133111EBULL
#define CT_SALT_BEDROCK    0x424544523C6EF372ULL
#define CT_POS_SALT_Z      0x165667B19E3779F9ULL

__device__ __forceinline__ float ct_f_fade(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

__device__ __forceinline__ float ct_f_lerp(float a, float b, float t) {
    return fmaf(b - a, t, a);
}

__device__ __forceinline__ float ct_f_grad2(uint8_t hash, float x, float z) {
    uint8_t g = hash & 7u;
    switch (g) {
        case 0: return x + z;
        case 1: return -x + z;
        case 2: return x - z;
        case 3: return -x - z;
        case 4: return x;
        case 5: return -x;
        case 6: return z;
        default: return -z;
    }
}

__device__ __forceinline__ float ct_f_grad3(uint8_t hash, float x, float y, float z) {
    uint8_t g = hash & 15u;
    switch (g) {
        case 0: return x + y;
        case 1: return -x + y;
        case 2: return x - y;
        case 3: return -x - y;
        case 4: return x + z;
        case 5: return -x + z;
        case 6: return x - z;
        case 7: return -x - z;
        case 8: return y + z;
        case 9: return -y + z;
        case 10: return y - z;
        case 11: return -y - z;
        case 12: return x + y;
        case 13: return -x + y;
        case 14: return -y + z;
        default: return -y - z;
    }
}

__device__ __forceinline__ float ct_f_perlin2(const CtPerlinDesc* p, float x, float z) {
    if (!p->offsets_2d_finite || !isfinite(x) || !isfinite(z)) return 0.0f;
    float dx = x + (float)p->xo;
    float dz = z + (float)p->zo;
    float fx = floorf(dx);
    float fz = floorf(dz);
    uint32_t xi0 = (uint32_t)(((int32_t)fx) & 255);
    uint32_t zi0 = (uint32_t)(((int32_t)fz) & 255);
    uint32_t zi1 = (zi0 + 1u) & 255u;
    float rx = dx - fx;
    float rz = dz - fz;
    float u = ct_f_fade(rx);
    float w = ct_f_fade(rz);
    uint32_t a = p->perm512[xi0];
    uint32_t b = p->perm512[xi0 + 1u];
    float x0 = ct_f_lerp(ct_f_grad2(p->perm512[a + zi0], rx, rz), ct_f_grad2(p->perm512[b + zi0], rx - 1.0f, rz), u);
    float x1 = ct_f_lerp(ct_f_grad2(p->perm512[a + zi1], rx, rz - 1.0f), ct_f_grad2(p->perm512[b + zi1], rx - 1.0f, rz - 1.0f), u);
    return ct_f_lerp(x0, x1, w);
}

__device__ __forceinline__ float ct_f_perlin3(const CtPerlinDesc* p, float x, float y, float z) {
    if (!p->offsets_3d_finite || !isfinite(x) || !isfinite(y) || !isfinite(z)) return 0.0f;
    float dx = x + (float)p->xo;
    float dy = y + (float)p->yo;
    float dz = z + (float)p->zo;
    float fx = floorf(dx);
    float fy = floorf(dy);
    float fz = floorf(dz);
    uint32_t xi0 = (uint32_t)(((int32_t)fx) & 255);
    uint32_t yi0 = (uint32_t)(((int32_t)fy) & 255);
    uint32_t zi0 = (uint32_t)(((int32_t)fz) & 255);
    uint32_t yi1 = (yi0 + 1u) & 255u;
    uint32_t zi1 = (zi0 + 1u) & 255u;
    float rx = dx - fx;
    float ry = dy - fy;
    float rz = dz - fz;
    float u = ct_f_fade(rx);
    float v = ct_f_fade(ry);
    float w = ct_f_fade(rz);
    uint32_t a = p->perm512[xi0];
    uint32_t b = p->perm512[xi0 + 1u];
    uint32_t aa = p->perm512[a + yi0];
    uint32_t ab = p->perm512[a + yi1];
    uint32_t ba = p->perm512[b + yi0];
    uint32_t bb = p->perm512[b + yi1];
    float g000 = ct_f_grad3(p->perm512[aa + zi0], rx, ry, rz);
    float g100 = ct_f_grad3(p->perm512[ba + zi0], rx - 1.0f, ry, rz);
    float g010 = ct_f_grad3(p->perm512[ab + zi0], rx, ry - 1.0f, rz);
    float g110 = ct_f_grad3(p->perm512[bb + zi0], rx - 1.0f, ry - 1.0f, rz);
    float g001 = ct_f_grad3(p->perm512[aa + zi1], rx, ry, rz - 1.0f);
    float g101 = ct_f_grad3(p->perm512[ba + zi1], rx - 1.0f, ry, rz - 1.0f);
    float g011 = ct_f_grad3(p->perm512[ab + zi1], rx, ry - 1.0f, rz - 1.0f);
    float g111 = ct_f_grad3(p->perm512[bb + zi1], rx - 1.0f, ry - 1.0f, rz - 1.0f);
    float l00 = ct_f_lerp(g000, g100, u);
    float l10 = ct_f_lerp(g010, g110, u);
    float l01 = ct_f_lerp(g001, g101, u);
    float l11 = ct_f_lerp(g011, g111, u);
    float l0 = ct_f_lerp(l00, l10, v);
    float l1 = ct_f_lerp(l01, l11, v);
    return ct_f_lerp(l0, l1, w);
}

__device__ __forceinline__ float ct_f_octave2(const CtOctaveEntryDesc* octs, int32_t count, float x, float z) {
    float total = 0.0f;
    for (int32_t i = 0; i < count; ++i) {
        float f = (float)octs[i].freq;
        float scale = (float)(octs[i].weight * octs[i].amp);
        total = fmaf(ct_f_perlin2(&octs[i].perlin, x * f, z * f), scale, total);
    }
    return total;
}

__device__ __forceinline__ float ct_f_octave3(const CtOctaveEntryDesc* octs, int32_t count, float x, float y, float z) {
    float total = 0.0f;
    for (int32_t i = 0; i < count; ++i) {
        float f = (float)octs[i].freq;
        float scale = (float)(octs[i].weight * octs[i].amp);
        total = fmaf(ct_f_perlin3(&octs[i].perlin, x * f, y * f, z * f), scale, total);
    }
    return total;
}

__device__ __forceinline__ float ct_f_normal2(const CtNormalNoiseDesc* n, float x, float z) {
    if (n->value_factor == 0.0) return 0.0f;
    float a = ct_f_octave2(n->first, n->first_count, x, z);
    float b = ct_f_octave2(n->second, n->second_count, x * CT_NORMAL_FACTOR_F, z * CT_NORMAL_FACTOR_F);
    return (a + b) * (float)n->value_factor;
}

__device__ __forceinline__ float ct_f_normal3(const CtNormalNoiseDesc* n, float x, float y, float z) {
    if (n->value_factor == 0.0) return 0.0f;
    float a = ct_f_octave3(n->first, n->first_count, x, y, z);
    float b = ct_f_octave3(n->second, n->second_count, x * CT_NORMAL_FACTOR_F, y * CT_NORMAL_FACTOR_F, z * CT_NORMAL_FACTOR_F);
    return (a + b) * (float)n->value_factor;
}

__device__ __forceinline__ float ct_f_clamp(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

__device__ float ct_f_eval_y_grad(const CtDensityNodeDesc* nd, float y) {
    float p0 = (float)nd->p0, p1 = (float)nd->p1, v0 = (float)nd->p2, v1 = (float)nd->p3;
    if (p0 == p1) return (y < p0) ? v0 : v1;
    if (p0 < p1) {
        if (y <= p0) return v0;
        if (y >= p1) return v1;
        return ct_f_lerp(v0, v1, ct_f_clamp((y - p0) / (p1 - p0), 0.0f, 1.0f));
    } else {
        if (y >= p0) return v0;
        if (y <= p1) return v1;
        return ct_f_lerp(v0, v1, ct_f_clamp((y - p0) / (p1 - p0), 0.0f, 1.0f));
    }
}

__device__ float ct_f_eval_spline(const CtSplineDesc* sp, float x) {
    uint32_t n = sp->count;
    if (n == 0u) return 0.0f;
    if (n == 1u || x <= (float)sp->knots[0].loc) return (float)sp->knots[0].val;
    if (x >= (float)sp->knots[n - 1u].loc) return (float)sp->knots[n - 1u].val;
    uint32_t lo = 0u, hi = n - 1u;
    while (hi - lo > 1u) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if ((float)sp->knots[mid].loc <= x) lo = mid;
        else hi = mid;
    }
    float x0 = (float)sp->knots[lo].loc, x1 = (float)sp->knots[lo + 1u].loc;
    float y0 = (float)sp->knots[lo].val, y1 = (float)sp->knots[lo + 1u].val;
    float d0 = (float)sp->knots[lo].deriv, d1 = (float)sp->knots[lo + 1u].deriv;
    float dx = x1 - x0;
    if (dx <= 0.0f) return y0;
    float t = ct_f_clamp((x - x0) / dx, 0.0f, 1.0f);
    float dv = y1 - y0;
    float p = d0 * dx - dv;
    float q = -d1 * dx + dv;
    return ct_f_lerp(y0, y1, t) + t * (1.0f - t) * ct_f_lerp(p, q, t);
}

__device__ float ct_f_eval_node(
    const CtGenConfigDesc* cfg,
    uint32_t ni,
    float x, float y, float z,
    const float* scratch
) {
    const CtDensityNodeDesc* nd = &cfg->nodes[ni];
    float va = (nd->a != CT_NO_NODE && nd->a < ni) ? scratch[nd->a] : 0.0f;
    float vb = (nd->b != CT_NO_NODE && nd->b < ni) ? scratch[nd->b] : 0.0f;
    float vc = (nd->c != CT_NO_NODE && nd->c < ni) ? scratch[nd->c] : 0.0f;
    switch (nd->op) {
        case CT_DOP_CONST: return (float)nd->p0;
        case CT_DOP_ADD: return va + vb;
        case CT_DOP_MUL: return va * vb;
        case CT_DOP_MIN: return fminf(va, vb);
        case CT_DOP_MAX: return fmaxf(va, vb);
        case CT_DOP_CLAMP: return ct_f_clamp(va, (float)nd->p0, (float)nd->p1);
        case CT_DOP_ABS: return fabsf(va);
        case CT_DOP_SQUEEZE: {
            float c = ct_f_clamp(va, -1.0f, 1.0f);
            return c * 0.5f - c * c * c / 24.0f;
        }
        case CT_DOP_SQUARE: return va * va;
        case CT_DOP_CUBE: return va * va * va;
        case CT_DOP_HALF_NEG: return va > 0.0f ? va : va * 0.5f;
        case CT_DOP_QUARTER_NEG: return va > 0.0f ? va : va * 0.25f;
        case CT_DOP_Y_GRAD: return ct_f_eval_y_grad(nd, y);
        case CT_DOP_NOISE2D:
            return (nd->aux < cfg->noise_count)
                ? ct_f_normal2(&cfg->noises[nd->aux], (x + va) * (float)nd->p0, (z + vb) * (float)nd->p1) : 0.0f;
        case CT_DOP_NOISE3D:
            return (nd->aux < cfg->noise_count)
                ? ct_f_normal3(&cfg->noises[nd->aux], (x + va) * (float)nd->p0, (y + vb) * (float)nd->p1, (z + vc) * (float)nd->p2) : 0.0f;
        case CT_DOP_SHIFT_A:
            return (nd->aux < cfg->noise_count)
                ? ct_f_normal3(&cfg->noises[nd->aux], x * 0.25f, 0.0f, z * 0.25f) * 4.0f : 0.0f;
        case CT_DOP_SHIFT_B:
            return (nd->aux < cfg->noise_count)
                ? ct_f_normal3(&cfg->noises[nd->aux], z * 0.25f, x * 0.25f, 0.0f) * 4.0f : 0.0f;
        case CT_DOP_SPLINE:
            return (nd->aux < cfg->spline_count) ? ct_f_eval_spline(&cfg->splines[nd->aux], va) : 0.0f;
        case CT_DOP_INTERPOLATE:
            return (nd->b == CT_NO_NODE) ? va : ct_f_lerp(va, vb, ct_f_clamp((nd->c != CT_NO_NODE) ? vc : (float)nd->p0, 0.0f, 1.0f));
        default: return 0.0f;
    }
}

__device__ uint8_t ct_f_classify_slab(
    const CtGenConfigDesc* cfg,
    float wy,
    const float* xz_min,
    const float* xz_max
) {
    if (!cfg->density_valid) return CT_SLAB_ALL_NEG;
    float lo[CT_MAX_DENSITY_NODES];
    float hi[CT_MAX_DENSITY_NODES];
    uint32_t n = cfg->node_count;
    for (uint32_t i = 0; i < n; ++i) {
        const CtDensityNodeDesc* nd = &cfg->nodes[i];
        if (nd->dep == 0) {
            lo[i] = (float)nd->const_val;
            hi[i] = (float)nd->const_val;
        } else if (nd->dep == 2) {
            lo[i] = xz_min[i];
            hi[i] = xz_max[i];
        } else {
            float alo = (nd->a != CT_NO_NODE && nd->a < i) ? lo[nd->a] : 0.0f;
            float ahi = (nd->a != CT_NO_NODE && nd->a < i) ? hi[nd->a] : 0.0f;
            float blo = (nd->b != CT_NO_NODE && nd->b < i) ? lo[nd->b] : 0.0f;
            float bhi = (nd->b != CT_NO_NODE && nd->b < i) ? hi[nd->b] : 0.0f;
            float rlo = -1.0e30f, rhi = 1.0e30f;
            if (nd->op == CT_DOP_Y_GRAD) {
                float yv = ct_f_eval_y_grad(nd, wy);
                rlo = yv; rhi = yv;
            } else if (nd->op == CT_DOP_NOISE3D || nd->op == CT_DOP_NOISE2D) {
                float mv = (nd->aux < cfg->noise_count) ? (float)cfg->noises[nd->aux].max_value : 0.0f;
                rlo = -mv; rhi = mv;
            } else if (nd->op == CT_DOP_ADD) {
                if (fabsf(alo) > 1.0e6f || fabsf(ahi) > 1.0e6f || fabsf(blo) > 1.0e6f || fabsf(bhi) > 1.0e6f) {
                    rlo = -1.0e30f; rhi = 1.0e30f;
                } else {
                    rlo = alo + blo; rhi = ahi + bhi;
                }
            } else if (nd->op == CT_DOP_MUL) {
                if (fabsf(alo) > 1.0e6f || fabsf(ahi) > 1.0e6f || fabsf(blo) > 1.0e6f || fabsf(bhi) > 1.0e6f) {
                    rlo = -1.0e30f; rhi = 1.0e30f;
                } else {
                    float p0 = alo * blo, p1 = alo * bhi, p2 = ahi * blo, p3 = ahi * bhi;
                    rlo = fminf(fminf(p0, p1), fminf(p2, p3));
                    rhi = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
                }
            } else if (nd->op == CT_DOP_MIN) {
                rlo = fminf(alo, blo); rhi = fminf(ahi, bhi);
            } else if (nd->op == CT_DOP_MAX) {
                rlo = fmaxf(alo, blo); rhi = fmaxf(ahi, bhi);
            } else if (nd->op == CT_DOP_CLAMP) {
                rlo = ct_f_clamp(alo, (float)nd->p0, (float)nd->p1);
                rhi = ct_f_clamp(ahi, (float)nd->p0, (float)nd->p1);
            } else if (nd->op == CT_DOP_SPLINE) {
                if (nd->aux < cfg->spline_count) {
                    rlo = (float)cfg->splines[nd->aux].min_bound;
                    rhi = (float)cfg->splines[nd->aux].max_bound;
                }
            } else if (nd->op == CT_DOP_INTERPOLATE) {
                if (nd->b == CT_NO_NODE) { rlo = alo; rhi = ahi; }
                else { rlo = -1.0e30f; rhi = 1.0e30f; }
            }
            lo[i] = rlo; hi[i] = rhi;
        }
    }
    uint32_t r = cfg->density_root;
    if (lo[r] > CT_INTERVAL_EPS_F) return CT_SLAB_ALL_POS;
    if (hi[r] < -CT_INTERVAL_EPS_F) return CT_SLAB_ALL_NEG;
    return CT_SLAB_MIXED;
}

__device__ __forceinline__ int64_t ct_f_span_dist(int32_t lo, int32_t hi, int32_t v) {
    int64_t v64 = (int64_t)v;
    if (v64 > (int64_t)hi) return v64 - (int64_t)hi;
    if (v64 < (int64_t)lo) return (int64_t)lo - v64;
    return 0LL;
}

__device__ uint16_t ct_f_find_biome(
    const CtGenConfigDesc* cfg,
    int32_t t, int32_t h, int32_t c, int32_t e, int32_t d, int32_t w
) {
    uint32_t n = cfg->biome_target_count;
    if (n == 0u) return cfg->default_biome;
    uint16_t best_id = cfg->biome_targets[0].biome_id;
    int64_t best_dist = INT64_MAX;
    for (uint32_t i = 0; i < n; ++i) {
        const CtBiomeTargetDesc* bt = &cfg->biome_targets[i];
        int64_t dt = ct_f_span_dist(bt->temp_min, bt->temp_max, t);
        int64_t dh = ct_f_span_dist(bt->humid_min, bt->humid_max, h);
        int64_t dc = ct_f_span_dist(bt->cont_min, bt->cont_max, c);
        int64_t de = ct_f_span_dist(bt->erosion_min, bt->erosion_max, e);
        int64_t dd = ct_f_span_dist(bt->depth_min, bt->depth_max, d);
        int64_t dw = ct_f_span_dist(bt->weird_min, bt->weird_max, w);
        int64_t doff = (int64_t)bt->offset;
        int64_t acc = dt*dt + dh*dh + dc*dc + de*de + dd*dd + dw*dw + doff*doff;
        if (i == 0 || acc < best_dist) {
            best_dist = acc;
            best_id = bt->biome_id;
            if (acc == 0LL) return best_id;
        }
    }
    return best_id;
}

__device__ __forceinline__ uint64_t ct_f_mix_stafford(uint64_t z) {
    uint64_t a = (z ^ (z >> 30)) * CT_STAFFORD_MUL1;
    uint64_t b = (a ^ (a >> 27)) * CT_STAFFORD_MUL2;
    return b ^ (b >> 31);
}

__device__ __forceinline__ bool ct_f_bedrock_rolls(uint64_t seed, int64_t wx, int32_t wy, int64_t wz, uint64_t denom) {
    uint64_t h0 = ct_f_mix_stafford((uint64_t)wx + CT_SILVER_RATIO_64);
    uint64_t h1 = ct_f_mix_stafford((h0 ^ (uint64_t)(int64_t)wy) + CT_GOLDEN_RATIO_64);
    uint64_t hp = ct_f_mix_stafford((h1 ^ (uint64_t)wz) + CT_POS_SALT_Z);
    return (ct_f_mix_stafford(seed ^ CT_SALT_BEDROCK ^ hp) % denom) == 0ULL;
}

__device__ bool ct_f_eval_surface(
    const CtGenConfigDesc* cfg,
    int32_t y, int32_t surface_y, int32_t depth_above, int32_t depth_below,
    uint16_t biome, int32_t water_y, float surf_noise,
    uint32_t* out_state
) {
    uint32_t n_rules = cfg->surface_rule_count;
    uint32_t n_roots = cfg->surface_root_count;
    for (uint32_t ri = 0; ri < n_roots; ++ri) {
        uint32_t cur = cfg->surface_roots[ri];
        uint32_t steps = 0;
        while (cur < n_rules && steps < n_rules) {
            steps++;
            const CtSurfaceRuleDesc* r = &cfg->surface_rules[cur];
            if (r->tag == CT_SR_STATE) { *out_state = r->u_param; return true; }
            else if (r->tag == CT_SR_ABOVE_Y) {
                int32_t base = (r->u_param == CT_YANCHOR_SURFACE) ? surface_y
                             : ((r->u_param == CT_YANCHOR_WATER) ? water_y : 0);
                if (y >= base + r->i_param) cur = r->then_rule; else break;
            } else if (r->tag == CT_SR_BELOW_Y) {
                int32_t base = (r->u_param == CT_YANCHOR_SURFACE) ? surface_y
                             : ((r->u_param == CT_YANCHOR_WATER) ? water_y : 0);
                if (y < base + r->i_param) cur = r->then_rule; else break;
            } else if (r->tag == CT_SR_BIOME_IS) {
                if (biome == (uint16_t)r->i_param) cur = r->then_rule; else break;
            } else if (r->tag == CT_SR_STONE_DEPTH) {
                int32_t d = (r->u_param != 0u) ? depth_below : depth_above;
                if (d >= 0 && d <= r->i_param) cur = r->then_rule; else break;
            } else if (r->tag == CT_SR_NOISE_THRESHOLD) {
                if (surf_noise >= (float)r->min_noise && surf_noise <= (float)r->max_noise) cur = r->then_rule; else break;
            } else break;
        }
    }
    return false;
}

__global__ void k_chunk_gen_fast_f32(
    const CtGenConfigDesc* __restrict__ cfg,
    uint64_t seed,
    const int32_t* __restrict__ coords_xz,
    uint32_t count,
    uint32_t* __restrict__ all_voxels,
    uint16_t* __restrict__ all_biomes,
    int32_t* __restrict__ all_max_ne
) {
    uint32_t chunk_idx = blockIdx.x;
    if (chunk_idx >= count) return;

    int32_t tid = threadIdx.x;
    int32_t lx = tid & 15;
    int32_t lz = tid >> 4;
    int32_t cx_chunk = coords_xz[chunk_idx * 2u];
    int32_t cz_chunk = coords_xz[chunk_idx * 2u + 1u];
    int64_t wx0 = (int64_t)cx_chunk * 16LL;
    int64_t wz0 = (int64_t)cz_chunk * 16LL;
    int32_t min_y = cfg->min_y;
    int32_t h = cfg->height;
    int32_t sea_y = cfg->sea_level;
    int32_t layers = (h + 3) / 4;
    if (h <= 0) {
        if (tid == 0) all_max_ne[chunk_idx] = -1;
        return;
    }

    uint32_t* voxels = all_voxels + (size_t)chunk_idx * (size_t)(256 * h);
    uint16_t* biomes = all_biomes + (size_t)chunk_idx * (size_t)(16 * layers);

    __shared__ float s_bot[25];
    __shared__ float s_top[25];
    __shared__ float s_xz_min[CT_MAX_DENSITY_NODES];
    __shared__ float s_xz_max[CT_MAX_DENSITY_NODES];
    __shared__ uint8_t s_bot_sign;
    __shared__ uint8_t s_top_sign;
    __shared__ uint8_t s_bot_evaled;
    __shared__ int32_t s_max_ne;
    __shared__ int32_t s_max_carv;
    __shared__ int32_t s_solid_floor_ry;
    __shared__ uint8_t s_floor_intact;

    float corner_xz[CT_MAX_DENSITY_NODES];
    float cwx = 0.0f, cwz = 0.0f;
    if (tid < 25) {
        cwx = (float)(wx0 + (int64_t)(tid % 5) * 4LL);
        cwz = (float)(wz0 + (int64_t)(tid / 5) * 4LL);
        for (uint32_t i = 0; i < cfg->node_count; ++i) {
            if (cfg->nodes[i].dep == 0) corner_xz[i] = (float)cfg->nodes[i].const_val;
        }
        for (uint32_t oi = 0; oi < cfg->xz_op_count; ++oi) {
            uint32_t ni = cfg->xz_ops[oi];
            corner_xz[ni] = ct_f_eval_node(cfg, ni, cwx, 0.0f, cwz, corner_xz);
        }
    }

    if (tid >= 32 && tid < 48) {
        int32_t btid = tid - 32;
        int32_t qx = btid & 3;
        int32_t qz = btid >> 2;
        float wx = (float)(wx0 + (int64_t)qx * 4LL + 2LL);
        float wz = (float)(wz0 + (int64_t)qz * 4LL + 2LL);
        int32_t qt = (int32_t)(ct_f_normal2(&cfg->cave_noise, (wx + 1137.0f) * 0.12f, (wz - 2741.0f) * 0.12f) * 10000.0f);
        int32_t qh = (int32_t)(ct_f_normal2(&cfg->cave_noise, (wx - 3917.0f) * 0.12f, (wz + 1861.0f) * 0.12f) * 10000.0f);
        float cont = (cfg->noise_count > 0u)
            ? ct_f_normal2(&cfg->noises[0], wx, wz)
            : ct_f_normal2(&cfg->cave_noise, (wx + 503.0f) * 0.08f, (wz + 911.0f) * 0.08f);
        int32_t qc = (int32_t)(cont * 10000.0f);
        int32_t qe = (int32_t)(ct_f_normal2(&cfg->cave_noise, (wx + 7129.0f) * 0.09f, (wz + 421.0f) * 0.09f) * 10000.0f);
        int32_t qw = (int32_t)(ct_f_normal2(&cfg->cave_noise, (wx - 823.0f) * 0.15f, (wz - 6311.0f) * 0.15f) * 10000.0f);
        if (cfg->biomes_depth_invariant) {
            int32_t qd = (int32_t)(((float)(sea_y - (min_y + 2)) / (float)h) * 10000.0f);
            uint16_t bid = ct_f_find_biome(cfg, qt, qh, qc, qe, qd, qw);
            for (int32_t qy = 0; qy < layers; ++qy) biomes[(qy * 4 + qz) * 4 + qx] = bid;
        } else {
            for (int32_t qy = 0; qy < layers; ++qy) {
                int32_t qd = (int32_t)(((float)(sea_y - (min_y + qy * 4 + 2)) / (float)h) * 10000.0f);
                biomes[(qy * 4 + qz) * 4 + qx] = ct_f_find_biome(cfg, qt, qh, qc, qe, qd, qw);
            }
        }
    }

    __syncthreads();
    for (uint32_t oi = 0; oi < cfg->xz_op_count; ++oi) {
        uint32_t ni = cfg->xz_ops[oi];
        if (tid < 25) s_bot[tid] = corner_xz[ni];
        __syncthreads();
        if (tid == 0) {
            float mn = s_bot[0], mx = s_bot[0];
            for (int k = 1; k < 25; ++k) {
                mn = fminf(mn, s_bot[k]);
                mx = fmaxf(mx, s_bot[k]);
            }
            s_xz_min[ni] = mn;
            s_xz_max[ni] = mx;
        }
        __syncthreads();
    }

    bool has_water = (cfg->water_state != cfg->air_state);
    bool has_deepslate = (cfg->deepslate_state != cfg->air_state);
    bool has_bedrock = (cfg->bedrock_state != cfg->air_state);

    if (tid == 0) {
        s_bot_sign = ct_f_classify_slab(cfg, (float)min_y, s_xz_min, s_xz_max);
        s_bot_evaled = (s_bot_sign == CT_SLAB_MIXED) ? 1u : 0u;
        s_max_ne = -1; s_max_carv = -1; s_solid_floor_ry = -1; s_floor_intact = 1u;
    }
    __syncthreads();

    if (s_bot_evaled && tid < 25) {
        float wyb = (float)min_y;
        for (uint32_t yi = 0; yi < cfg->y_op_count; ++yi) corner_xz[cfg->y_ops[yi]] = ct_f_eval_node(cfg, cfg->y_ops[yi], cwx, wyb, cwz, corner_xz);
        for (uint32_t xi = 0; xi < cfg->xyz_op_count; ++xi) corner_xz[cfg->xyz_ops[xi]] = ct_f_eval_node(cfg, cfg->xyz_ops[xi], cwx, wyb, cwz, corner_xz);
        s_bot[tid] = corner_xz[cfg->density_root];
    }
    __syncthreads();

    int32_t col_max_ne = -1, col_max_carv = -1;
    int32_t gx = lx >> 2, gz = lz >> 2;
    float tx = (float)(lx & 3) * 0.25f, tz = (float)(lz & 3) * 0.25f;
    int32_t c00 = gz * 5 + gx, c10 = c00 + 1, c01 = c00 + 5, c11 = c01 + 1;

    for (int32_t y0 = 0; y0 < h; y0 += 4) {
        float wyt = (float)(min_y + y0 + 4);
        int32_t rows = (y0 + 4 <= h) ? 4 : (h - y0);
        if (tid == 0) s_top_sign = ct_f_classify_slab(cfg, wyt, s_xz_min, s_xz_max);
        __syncthreads();
        uint8_t bsign = s_bot_sign, tsign = s_top_sign;
        if (bsign == CT_SLAB_ALL_POS && tsign == CT_SLAB_ALL_POS) {
            if (tid == 0 && s_floor_intact && cfg->stone_state != cfg->air_state && cfg->stone_state != cfg->water_state)
                s_solid_floor_ry = y0 + rows - 1;
            for (int32_t cy = 0; cy < rows; ++cy) {
                int32_t ry = y0 + cy;
                uint32_t st = (min_y + ry < 0 && has_deepslate) ? cfg->deepslate_state : cfg->stone_state;
                voxels[ry * 256 + tid] = st;
                if (st != cfg->air_state) { col_max_ne = ry; col_max_carv = ry; }
            }
            __syncthreads();
            if (tid == 0) { s_bot_sign = CT_SLAB_ALL_POS; s_bot_evaled = 0u; }
            __syncthreads();
        } else if (bsign == CT_SLAB_ALL_NEG && tsign == CT_SLAB_ALL_NEG) {
            if (tid == 0) s_floor_intact = 0u;
            for (int32_t cy = 0; cy < rows; ++cy) {
                int32_t ry = y0 + cy;
                uint32_t st = (has_water && min_y + ry < sea_y) ? cfg->water_state : cfg->air_state;
                voxels[ry * 256 + tid] = st;
                if (st != cfg->air_state) col_max_ne = ry;
            }
            __syncthreads();
            if (tid == 0) { s_bot_sign = CT_SLAB_ALL_NEG; s_bot_evaled = 0u; }
            __syncthreads();
        } else {
            if (tid == 0) s_floor_intact = 0u;
            if (!s_bot_evaled && tid < 25) {
                float wyb = (float)(min_y + y0);
                for (uint32_t yi = 0; yi < cfg->y_op_count; ++yi) corner_xz[cfg->y_ops[yi]] = ct_f_eval_node(cfg, cfg->y_ops[yi], cwx, wyb, cwz, corner_xz);
                for (uint32_t xi = 0; xi < cfg->xyz_op_count; ++xi) corner_xz[cfg->xyz_ops[xi]] = ct_f_eval_node(cfg, cfg->xyz_ops[xi], cwx, wyb, cwz, corner_xz);
                s_bot[tid] = corner_xz[cfg->density_root];
            }
            if (tid < 25) {
                for (uint32_t yi = 0; yi < cfg->y_op_count; ++yi) corner_xz[cfg->y_ops[yi]] = ct_f_eval_node(cfg, cfg->y_ops[yi], cwx, wyt, cwz, corner_xz);
                for (uint32_t xi = 0; xi < cfg->xyz_op_count; ++xi) corner_xz[cfg->xyz_ops[xi]] = ct_f_eval_node(cfg, cfg->xyz_ops[xi], cwx, wyt, cwz, corner_xz);
                s_top[tid] = corner_xz[cfg->density_root];
            }
            __syncthreads();
            float b00 = s_bot[c00], b10 = s_bot[c10], b01 = s_bot[c01], b11 = s_bot[c11];
            float t00 = s_top[c00], t10 = s_top[c10], t01 = s_top[c01], t11 = s_top[c11];
            for (int32_t cy = 0; cy < rows; ++cy) {
                int32_t ry = y0 + cy;
                int32_t wy = min_y + ry;
                float ty = (float)cy * 0.25f;
                float d00 = ct_f_lerp(b00, t00, ty), d10 = ct_f_lerp(b10, t10, ty);
                float d01 = ct_f_lerp(b01, t01, ty), d11 = ct_f_lerp(b11, t11, ty);
                float d = ct_f_lerp(ct_f_lerp(d00, d01, tz), ct_f_lerp(d10, d11, tz), tx);
                uint32_t solid_state = (wy < 0 && has_deepslate) ? cfg->deepslate_state : cfg->stone_state;
                uint32_t open_state = (has_water && wy < sea_y) ? cfg->water_state : cfg->air_state;
                uint32_t st = (d > 0.0f) ? solid_state : open_state;
                voxels[ry * 256 + tid] = st;
                if (st != cfg->air_state) {
                    col_max_ne = ry;
                    if (st == cfg->stone_state || (has_deepslate && st == cfg->deepslate_state)) col_max_carv = ry;
                }
            }
            __syncthreads();
            if (tid < 25) s_bot[tid] = s_top[tid];
            if (tid == 0) { s_bot_sign = tsign; s_bot_evaled = 1u; }
            __syncthreads();
        }
    }

    atomicMax(&s_max_ne, col_max_ne);
    __syncthreads();

    // Surface pass (with full upward depth_below_buf support for StoneDepth { below: true })
    {
        bool has_rules = (cfg->surface_root_count > 0u);
        int64_t wx = wx0 + (int64_t)lx, wz = wz0 + (int64_t)lz;
        int16_t depth_below_buf[512];
        int32_t below_cap = (h < 512) ? h : 512;
        if (has_rules && cfg->needs_depth_below) {
            int32_t d_up = 0;
            for (int32_t yu = 0; yu < below_cap; ++yu) {
                uint32_t st = voxels[yu * 256 + tid];
                if (st == cfg->air_state || st == cfg->water_state) {
                    depth_below_buf[yu] = 0;
                    d_up = 0;
                } else {
                    depth_below_buf[yu] = (int16_t)(d_up > 32767 ? 32767 : d_up);
                    d_up++;
                }
            }
        }
        float surf_noise = (has_rules && cfg->needs_surface_noise)
            ? ct_f_normal2(&cfg->cave_noise, (float)wx * 0.5f, (float)wz * 0.5f) : 0.0f;
        int32_t top_start = h;
        if (!cfg->needs_depth_below && s_max_ne >= 0) {
            int32_t bt = (s_max_ne + 1) > (has_bedrock ? 4 : 0) ? (s_max_ne + 1) : (has_bedrock ? 4 : 0);
            if (bt < h) top_start = bt;
        }
        int32_t floor_jump = (!cfg->needs_depth_below && s_solid_floor_ry >= 4 && (!has_rules || cfg->has_depth_cap))
            ? (s_solid_floor_ry + 1) : 0;
        int32_t surface_y = min_y, d_down = 0;
        bool saw_surface = false;
        col_max_carv = -1;
        col_max_ne = s_max_ne;
        int32_t y_off = top_start;
        while (y_off > 0) {
            if (y_off > 4 && y_off <= floor_jump && (!has_rules || d_down > cfg->max_depth_above)) {
                if (y_off - 1 > col_max_ne) col_max_ne = y_off - 1;
                if (y_off - 1 > col_max_carv) col_max_carv = y_off - 1;
                y_off = has_bedrock ? 4 : 0;
                if (y_off == 0) break;
            }
            y_off--;
            int32_t idx = y_off * 256 + tid;
            int32_t wy = min_y + y_off;
            if (has_bedrock && (y_off == 0 || (y_off < 4 && ct_f_bedrock_rolls(seed, wx, wy, wz, (uint64_t)(y_off + 1))))) {
                voxels[idx] = cfg->bedrock_state;
                if (y_off > col_max_ne) col_max_ne = y_off;
                d_down++; continue;
            }
            uint32_t cur = voxels[idx];
            if (cur == cfg->air_state || cur == cfg->water_state) { d_down = 0; continue; }
            if (!saw_surface) { surface_y = wy; saw_surface = true; }
            uint32_t final_st = cur;
            if (has_rules && (!cfg->has_depth_cap || d_down <= cfg->max_depth_above)) {
                int32_t qy = y_off >> 2;
                if (qy >= layers) qy = layers - 1;
                uint16_t bid = biomes[(qy * 4 + (lz >> 2)) * 4 + (lx >> 2)];
                int32_t db = (cfg->needs_depth_below && y_off < below_cap) ? (int32_t)depth_below_buf[y_off] : 0;
                uint32_t repl = 0u;
                if (ct_f_eval_surface(cfg, wy, surface_y, d_down, db, bid, sea_y, surf_noise, &repl)) {
                    voxels[idx] = repl; final_st = repl;
                }
            }
            if (final_st != cfg->air_state) {
                if (y_off > col_max_ne) col_max_ne = y_off;
                if (final_st == cfg->stone_state || (has_deepslate && final_st == cfg->deepslate_state)) {
                    if (y_off > col_max_carv) col_max_carv = y_off;
                }
            }
            d_down++;
        }
    }

    if (tid == 0) s_max_carv = -1;
    __syncthreads();
    atomicMax(&s_max_carv, col_max_carv);
    atomicMax(&s_max_ne, col_max_ne);
    __syncthreads();

    // Carve pass (full-rate FP32)
    int32_t carve_limit = (s_max_carv >= 0) ? ((s_max_carv + 1 < h) ? (s_max_carv + 1) : h) : 0;
    if (carve_limit > 0 && cfg->cave_noise.value_factor != 0.0) {
        if (tid < 25) s_bot[tid] = ct_f_normal3(&cfg->cave_noise, cwx, (float)min_y * 1.35f, cwz);
        __syncthreads();
        float thresh = (float)cfg->cave_thresh;
        float tguard = thresh - CT_SIGN_EPS_F;
        for (int32_t y0 = 0; y0 < carve_limit; y0 += 4) {
            if (tid < 25) s_top[tid] = ct_f_normal3(&cfg->cave_noise, cwx, (float)(min_y + y0 + 4) * 1.35f, cwz);
            __syncthreads();
            float b00 = s_bot[c00], b10 = s_bot[c10], b01 = s_bot[c01], b11 = s_bot[c11];
            float t00 = s_top[c00], t10 = s_top[c10], t01 = s_top[c01], t11 = s_top[c11];
            float mx = fmaxf(fmaxf(fmaxf(b00, b10), fmaxf(b01, b11)), fmaxf(fmaxf(t00, t10), fmaxf(t01, t11)));
            uint8_t carve_mask = 0u;
            int32_t rows = (y0 + 4 <= h) ? 4 : (h - y0);
            if (mx >= tguard) {
                for (int32_t cy = 0; cy < rows; ++cy) {
                    int32_t ry = y0 + cy;
                    if (has_bedrock && ry == 0) continue;
                    float ty = (float)cy * 0.25f;
                    float d00 = ct_f_lerp(b00, t00, ty), d10 = ct_f_lerp(b10, t10, ty);
                    float d01 = ct_f_lerp(b01, t01, ty), d11 = ct_f_lerp(b11, t11, ty);
                    float v = ct_f_lerp(ct_f_lerp(d00, d01, tz), ct_f_lerp(d10, d11, tz), tx);
                    if (v > thresh) {
                        int32_t idx = ry * 256 + tid;
                        uint32_t cur = voxels[idx];
                        if (cur != cfg->air_state && (cur == cfg->stone_state || (has_deepslate && cur == cfg->deepslate_state)) && cur != cfg->bedrock_state) {
                            bool fluid = false;
                            if (has_water) {
                                if (ry + 1 < h && voxels[idx + 256] == cfg->water_state) fluid = true;
                                else if (lx > 0 && voxels[idx - 1] == cfg->water_state) fluid = true;
                                else if (lx < 15 && voxels[idx + 1] == cfg->water_state) fluid = true;
                                else if (lz > 0 && voxels[idx - 16] == cfg->water_state) fluid = true;
                                else if (lz < 15 && voxels[idx + 16] == cfg->water_state) fluid = true;
                            }
                            if (!fluid) carve_mask |= (uint8_t)(1u << cy);
                        }
                    }
                }
            }
            __syncthreads();
            if (carve_mask != 0u) {
                for (int32_t cy = 0; cy < rows; ++cy) {
                    if ((carve_mask & (uint8_t)(1u << cy)) != 0u) {
                        voxels[(y0 + cy) * 256 + tid] = cfg->air_state;
                    }
                }
            }
            if (tid < 25) s_bot[tid] = s_top[tid];
            __syncthreads();
        }
    }

    if (tid == 0) all_max_ne[chunk_idx] = s_max_ne;
}

extern "C" void ct_launch_fast_f32(
    const CtGenConfigDesc* d_cfg,
    uint64_t seed,
    const int32_t* d_coords_xz,
    uint32_t count,
    uint32_t* d_voxels,
    uint16_t* d_biomes,
    int32_t* d_max_ne,
    cudaStream_t stream
) {
    if (count == 0u) return;
    k_chunk_gen_fast_f32<<<count, 256, 0, stream>>>(
        d_cfg, seed, d_coords_xz, count, d_voxels, d_biomes, d_max_ne
    );
}
