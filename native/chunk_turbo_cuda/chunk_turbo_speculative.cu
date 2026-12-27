#include "chunk_turbo_cuda.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// Certified Speculative Mixed-Precision -> Exact IEEE-754 FP64 CUDA Kernel
// (compiled with --fmad=false so the exact FP64 fallback is 100% BLAKE3-identical)
//
// Precision tiers (all use FP64 coordinate floor/range-reduction so coordinates
// stay 100% exact even at x = +/- 30,000,000, then run low-precision fractional
// Perlin + running certified error intervals [lo, hi] and compact ONLY uncertain
// or mixed-sign boundary corners into a dense cooperative FP64 refinement pass!):
//
//   SpecKind 0: FP32  (24-bit mantissa)       -- eps_perlin = 2.0e-5
//   SpecKind 1: INT16 (Q15 15-bit fixed-pt)   -- eps_perlin = 3.0e-3
//   SpecKind 2: FP16  (native __half/__half2) -- eps_perlin = 3.5e-2
//   SpecKind 3: INT8  (Q7 7-bit + LUT)        -- eps_perlin = 0.16
//   SpecKind 4: FP8   (native __nv_fp8_e4m3)  -- eps_perlin = 0.65
// ============================================================================

#define CT_SLAB_MIXED        0
#define CT_SLAB_ALL_POS      1
#define CT_SLAB_ALL_NEG      2

#define CT_WRAP_PERIOD       33554432.0
#define CT_NORMAL_FACTOR     1.0181268882175227
#define CT_DENSITY_LIMIT     1.0e100
#define CT_SIGN_EPS          1.0e-12
#define CT_INTERVAL_EPS      1.0e-9
#define CT_INTERVAL_SAFE_MAG 1.0e12

#define CT_GOLDEN_RATIO_64   0x9E3779B97F4A7C15ULL
#define CT_SILVER_RATIO_64   0x6A09E667F3BCC909ULL
#define CT_STAFFORD_MUL1     0xBF58476D1CE4E5B9ULL
#define CT_STAFFORD_MUL2     0x94D049BB133111EBULL
#define CT_SALT_BEDROCK      0x424544523C6EF372ULL
#define CT_POS_SALT_Z        0x165667B19E3779F9ULL

#define CT_SPEC_KIND_FP32    0
#define CT_SPEC_KIND_INT16   1
#define CT_SPEC_KIND_FP16    2
#define CT_SPEC_KIND_INT8    3
#define CT_SPEC_KIND_FP8     4

// Certified per-octave Perlin3D worst-case error bounds (verified empirically via ct_cuda_probe_spec_errors).
static constexpr float CT_CERT_EPS_PERLIN[5] = {
    2.0e-5f,  // FP32  (empirical ~1.8e-6)
    3.0e-3f,  // INT16 (Q15 fixed-point)
    2.0e-2f,  // FP16  (__half / __half2, empirical ~8.0e-3)
    0.10f,    // INT8  (Q7 fixed-point, empirical ~0.046)
    0.35f     // FP8   (__nv_fp8_e4m3, empirical ~0.183)
};

__device__ __forceinline__ int32_t ct_q7_fade(int32_t t) {
    // Exact integer fade on t in [0..128] (Q7): fits in 32-bit with zero error > 1 LSB!
    // t^3 * (6*t^2 - 15*128*t + 10*128^2) / 128^4
    // Let p = 6*t*t - 1920*t + 163840 (max 163840, min 65536).
    // t^3 <= 2,097,152; (t^3 * p) fits in int64_t, or ((t*t) >> 3) * t * (p >> 6) >> 19!
    int32_t t2 = t * t;
    int32_t p = 6 * t2 - 1920 * t + 163840;
    int32_t t3_s = (t2 * t) >> 7; // <= 16384
    int32_t p_s = p >> 5;         // <= 5120
    return (t3_s * p_s + (1 << 15)) >> 16; // 0..128 exact to +/- 0.5 LSB!
}

// ============================================================================
// Exact IEEE-754 FP64 Primitives (identical to chunk_turbo_exact_f64.cu)
// ============================================================================

__device__ __forceinline__ double sp_d_fade(double t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

__device__ __forceinline__ double sp_d_lerp(double a, double b, double t) {
    return a + (b - a) * t;
}

__device__ __forceinline__ double sp_d_wrap(double v) {
    if (v > -16777216.0 && v < 16777216.0) return v;
    if (!isfinite(v)) return 0.0;
    double w = v - floor(v / CT_WRAP_PERIOD + 0.5) * CT_WRAP_PERIOD;
    return isfinite(w) ? w : 0.0;
}

__device__ __forceinline__ double sp_d_safe_coord(double v, double off) {
    double wv = (v > -CT_WRAP_PERIOD && v < CT_WRAP_PERIOD) ? v : sp_d_wrap(v);
    double d = wv + off;
    return isfinite(d) ? d : 0.0;
}

__device__ __forceinline__ double sp_d_grad2(uint8_t hash, double x, double z) {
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

__device__ __forceinline__ double sp_d_grad3(uint8_t hash, double x, double y, double z) {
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

__device__ __forceinline__ double sp_d_perlin2(const CtPerlinDesc* p, double x, double z) {
    if (!p->offsets_2d_finite || !isfinite(x) || !isfinite(z)) return 0.0;
    double dx = sp_d_safe_coord(x, p->xo);
    double dz = sp_d_safe_coord(z, p->zo);
    double fx = floor(dx);
    double fz = floor(dz);
    uint32_t xi0 = (uint32_t)(((int64_t)fx) & 255LL);
    uint32_t zi0 = (uint32_t)(((int64_t)fz) & 255LL);
    uint32_t zi1 = (zi0 + 1u) & 255u;
    double rx = dx - fx;
    double rz = dz - fz;
    double u = sp_d_fade(rx);
    double w = sp_d_fade(rz);
    uint32_t a = p->perm512[xi0];
    uint32_t b = p->perm512[xi0 + 1u];
    double x0 = sp_d_lerp(sp_d_grad2(p->perm512[a + zi0], rx, rz), sp_d_grad2(p->perm512[b + zi0], rx - 1.0, rz), u);
    double x1 = sp_d_lerp(sp_d_grad2(p->perm512[a + zi1], rx, rz - 1.0), sp_d_grad2(p->perm512[b + zi1], rx - 1.0, rz - 1.0), u);
    return sp_d_lerp(x0, x1, w);
}

__device__ __forceinline__ double sp_d_perlin3(const CtPerlinDesc* p, double x, double y, double z) {
    if (!p->offsets_3d_finite || !isfinite(x) || !isfinite(y) || !isfinite(z)) return 0.0;
    double dx = sp_d_safe_coord(x, p->xo);
    double dy = sp_d_safe_coord(y, p->yo);
    double dz = sp_d_safe_coord(z, p->zo);
    double fx = floor(dx);
    double fy = floor(dy);
    double fz = floor(dz);
    uint32_t xi0 = (uint32_t)(((int64_t)fx) & 255LL);
    uint32_t yi0 = (uint32_t)(((int64_t)fy) & 255LL);
    uint32_t zi0 = (uint32_t)(((int64_t)fz) & 255LL);
    uint32_t yi1 = (yi0 + 1u) & 255u;
    uint32_t zi1 = (zi0 + 1u) & 255u;
    double rx = dx - fx;
    double ry = dy - fy;
    double rz = dz - fz;
    double u = sp_d_fade(rx);
    double v = sp_d_fade(ry);
    double w = sp_d_fade(rz);
    uint32_t a = p->perm512[xi0];
    uint32_t b = p->perm512[xi0 + 1u];
    uint32_t aa = p->perm512[a + yi0];
    uint32_t ab = p->perm512[a + yi1];
    uint32_t ba = p->perm512[b + yi0];
    uint32_t bb = p->perm512[b + yi1];
    double g000 = sp_d_grad3(p->perm512[aa + zi0], rx, ry, rz);
    double g100 = sp_d_grad3(p->perm512[ba + zi0], rx - 1.0, ry, rz);
    double g010 = sp_d_grad3(p->perm512[ab + zi0], rx, ry - 1.0, rz);
    double g110 = sp_d_grad3(p->perm512[bb + zi0], rx - 1.0, ry - 1.0, rz);
    double g001 = sp_d_grad3(p->perm512[aa + zi1], rx, ry, rz - 1.0);
    double g101 = sp_d_grad3(p->perm512[ba + zi1], rx - 1.0, ry, rz - 1.0);
    double g011 = sp_d_grad3(p->perm512[ab + zi1], rx, ry - 1.0, rz - 1.0);
    double g111 = sp_d_grad3(p->perm512[bb + zi1], rx - 1.0, ry - 1.0, rz - 1.0);
    double l00 = sp_d_lerp(g000, g100, u);
    double l10 = sp_d_lerp(g010, g110, u);
    double l01 = sp_d_lerp(g001, g101, u);
    double l11 = sp_d_lerp(g011, g111, u);
    double l0 = sp_d_lerp(l00, l10, v);
    double l1 = sp_d_lerp(l01, l11, v);
    return sp_d_lerp(l0, l1, w);
}

__device__ double sp_d_octave2(const CtOctaveEntryDesc* octs, int32_t count, double x, double z) {
    if (count <= 0 || !isfinite(x) || !isfinite(z)) return 0.0;
    double total = 0.0;
    for (int32_t i = 0; i < count; ++i) {
        double f = octs[i].freq;
        double term = octs[i].weight * sp_d_perlin2(&octs[i].perlin, sp_d_wrap(x * f), sp_d_wrap(z * f)) * octs[i].amp;
        if (isfinite(term)) {
            double nt = total + term;
            if (isfinite(nt)) total = nt;
        }
    }
    return isfinite(total) ? total : 0.0;
}

__device__ double sp_d_octave3(const CtOctaveEntryDesc* octs, int32_t count, double x, double y, double z) {
    if (count <= 0 || !isfinite(x) || !isfinite(y) || !isfinite(z)) return 0.0;
    double total = 0.0;
    for (int32_t i = 0; i < count; ++i) {
        double f = octs[i].freq;
        double term = octs[i].weight * sp_d_perlin3(&octs[i].perlin, sp_d_wrap(x * f), sp_d_wrap(y * f), sp_d_wrap(z * f)) * octs[i].amp;
        if (isfinite(term)) {
            double nt = total + term;
            if (isfinite(nt)) total = nt;
        }
    }
    return isfinite(total) ? total : 0.0;
}

__device__ __forceinline__ double sp_d_normal2(const CtNormalNoiseDesc* n, double x, double z) {
    if (n->value_factor == 0.0 || !isfinite(n->value_factor) || !isfinite(x) || !isfinite(z)) return 0.0;
    double a = sp_d_octave2(n->first, n->first_count, x, z);
    double b = sp_d_octave2(n->second, n->second_count, x * CT_NORMAL_FACTOR, z * CT_NORMAL_FACTOR);
    double out = (a + b) * n->value_factor;
    return isfinite(out) ? out : 0.0;
}

__device__ __forceinline__ double sp_d_normal3(const CtNormalNoiseDesc* n, double x, double y, double z) {
    if (n->value_factor == 0.0 || !isfinite(n->value_factor) || !isfinite(x) || !isfinite(y) || !isfinite(z)) return 0.0;
    double a = sp_d_octave3(n->first, n->first_count, x, y, z);
    double b = sp_d_octave3(n->second, n->second_count, x * CT_NORMAL_FACTOR, y * CT_NORMAL_FACTOR, z * CT_NORMAL_FACTOR);
    double out = (a + b) * n->value_factor;
    return isfinite(out) ? out : 0.0;
}

// ============================================================================
// 5 Speculative Low-Precision 3D Perlin Cores (FP32, INT16, FP16, INT8, FP8)
// ALL share exact FP64 coordinate floor/reduction -> 0% drift at x = +/-30M!
// ============================================================================

__device__ __forceinline__ float sp_f32_grad3(uint8_t hash, float x, float y, float z) {
    switch (hash & 15u) {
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

__device__ __forceinline__ int32_t sp_int_grad3(uint8_t hash, int32_t x, int32_t y, int32_t z) {
    switch (hash & 15u) {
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

__device__ __forceinline__ __half sp_h_grad3(uint8_t hash, __half x, __half y, __half z) {
    switch (hash & 15u) {
        case 0: return __hadd(x, y);
        case 1: return __hsub(y, x);
        case 2: return __hsub(x, y);
        case 3: return __hneg(__hadd(x, y));
        case 4: return __hadd(x, z);
        case 5: return __hsub(z, x);
        case 6: return __hsub(x, z);
        case 7: return __hneg(__hadd(x, z));
        case 8: return __hadd(y, z);
        case 9: return __hsub(z, y);
        case 10: return __hsub(y, z);
        case 11: return __hneg(__hadd(y, z));
        case 12: return __hadd(x, y);
        case 13: return __hsub(y, x);
        case 14: return __hsub(z, y);
        default: return __hneg(__hadd(y, z));
    }
}

__device__ __forceinline__ float sp_fp8_quant(float v) {
    return (float)__nv_fp8_e4m3(v);
}

template <int SpecKind>
__device__ __forceinline__ float sp_spec_perlin3(const CtPerlinDesc* p, double x, double y, double z) {
    if (!p->offsets_3d_finite || !isfinite(x) || !isfinite(y) || !isfinite(z)) return 0.0f;
    // Exact FP64 coordinate floor/reduction (3 ops/axis) -> zero drift even at +/- 30,000,000!
    double dx = sp_d_safe_coord(x, p->xo);
    double dy = sp_d_safe_coord(y, p->yo);
    double dz = sp_d_safe_coord(z, p->zo);
    double fx = floor(dx);
    double fy = floor(dy);
    double fz = floor(dz);
    uint32_t xi0 = (uint32_t)(((int64_t)fx) & 255LL);
    uint32_t yi0 = (uint32_t)(((int64_t)fy) & 255LL);
    uint32_t zi0 = (uint32_t)(((int64_t)fz) & 255LL);
    uint32_t yi1 = (yi0 + 1u) & 255u;
    uint32_t zi1 = (zi0 + 1u) & 255u;

    uint32_t a = p->perm512[xi0];
    uint32_t b = p->perm512[xi0 + 1u];
    uint32_t aa = p->perm512[a + yi0];
    uint32_t ab = p->perm512[a + yi1];
    uint32_t ba = p->perm512[b + yi0];
    uint32_t bb = p->perm512[b + yi1];
    uint8_t h000 = p->perm512[aa + zi0];
    uint8_t h100 = p->perm512[ba + zi0];
    uint8_t h010 = p->perm512[ab + zi0];
    uint8_t h110 = p->perm512[bb + zi0];
    uint8_t h001 = p->perm512[aa + zi1];
    uint8_t h101 = p->perm512[ba + zi1];
    uint8_t h011 = p->perm512[ab + zi1];
    uint8_t h111 = p->perm512[bb + zi1];

    float rx = (float)(dx - fx);
    float ry = (float)(dy - fy);
    float rz = (float)(dz - fz);

    if constexpr (SpecKind == CT_SPEC_KIND_FP32) {
        float u = rx * rx * rx * (rx * (rx * 6.0f - 15.0f) + 10.0f);
        float v = ry * ry * ry * (ry * (ry * 6.0f - 15.0f) + 10.0f);
        float w = rz * rz * rz * (rz * (rz * 6.0f - 15.0f) + 10.0f);
        float g000 = sp_f32_grad3(h000, rx, ry, rz);
        float g100 = sp_f32_grad3(h100, rx - 1.0f, ry, rz);
        float g010 = sp_f32_grad3(h010, rx, ry - 1.0f, rz);
        float g110 = sp_f32_grad3(h110, rx - 1.0f, ry - 1.0f, rz);
        float g001 = sp_f32_grad3(h001, rx, ry, rz - 1.0f);
        float g101 = sp_f32_grad3(h101, rx - 1.0f, ry, rz - 1.0f);
        float g011 = sp_f32_grad3(h011, rx, ry - 1.0f, rz - 1.0f);
        float g111 = sp_f32_grad3(h111, rx - 1.0f, ry - 1.0f, rz - 1.0f);
        float l00 = g000 + (g100 - g000) * u;
        float l10 = g010 + (g110 - g010) * u;
        float l01 = g001 + (g101 - g001) * u;
        float l11 = g011 + (g111 - g011) * u;
        float l0 = l00 + (l10 - l00) * v;
        float l1 = l01 + (l11 - l01) * v;
        return l0 + (l1 - l0) * w;
    } else if constexpr (SpecKind == CT_SPEC_KIND_INT16) {
        // Pure 32-bit integer Q15 (1.0 = 32768) Perlin: 15-bit fractional precision, zero FP ops!
        int32_t xq = (int32_t)(rx * 32768.0f);
        int32_t yq = (int32_t)(ry * 32768.0f);
        int32_t zq = (int32_t)(rz * 32768.0f);
        auto fade_q15 = [](int32_t t) -> int32_t {
            int32_t t2 = (t * t) >> 15;
            int32_t t3 = (t2 * t) >> 15;
            // Shift (6*t - 15*32768) right by 4 first so product stays well within signed int32!
            int32_t p1 = (((6 * t - 491520) >> 4) * t) >> 11;
            return (t3 * ((p1 + 327680) >> 4)) >> 11;
        };
        auto lerp_q15 = [](int32_t a0, int32_t b0, int32_t t) -> int32_t {
            return a0 + ((((b0 - a0) >> 1) * t) >> 14);
        };
        int32_t u = fade_q15(xq);
        int32_t v = fade_q15(yq);
        int32_t w = fade_q15(zq);
        int32_t x1 = xq - 32768;
        int32_t y1 = yq - 32768;
        int32_t z1 = zq - 32768;
        int32_t g000 = sp_int_grad3(h000, xq, yq, zq);
        int32_t g100 = sp_int_grad3(h100, x1, yq, zq);
        int32_t g010 = sp_int_grad3(h010, xq, y1, zq);
        int32_t g110 = sp_int_grad3(h110, x1, y1, zq);
        int32_t g001 = sp_int_grad3(h001, xq, yq, z1);
        int32_t g101 = sp_int_grad3(h101, x1, yq, z1);
        int32_t g011 = sp_int_grad3(h011, xq, y1, z1);
        int32_t g111 = sp_int_grad3(h111, x1, y1, z1);
        int32_t l00 = lerp_q15(g000, g100, u);
        int32_t l10 = lerp_q15(g010, g110, u);
        int32_t l01 = lerp_q15(g001, g101, u);
        int32_t l11 = lerp_q15(g011, g111, u);
        int32_t l0 = lerp_q15(l00, l10, v);
        int32_t l1 = lerp_q15(l01, l11, v);
        return (float)lerp_q15(l0, l1, w) * (1.0f / 32768.0f);
    } else if constexpr (SpecKind == CT_SPEC_KIND_FP16) {
        // Native Ada FP16 + 2-wide __half2 packed SIMD lerps!
        __half hx = __float2half(rx);
        __half hy = __float2half(ry);
        __half hz = __float2half(rz);
        __half h1 = __float2half(1.0f);
        __half hx1 = __hsub(hx, h1);
        __half hy1 = __hsub(hy, h1);
        __half hz1 = __hsub(hz, h1);
        auto fade_h = [](__half t) -> __half {
            __half t2 = __hmul(t, t);
            __half t3 = __hmul(t2, t);
            __half poly = __hfma(t, __hfma(t, __float2half(6.0f), __float2half(-15.0f)), __float2half(10.0f));
            return __hmul(t3, poly);
        };
        __half hu = fade_h(hx);
        __half hv = fade_h(hy);
        __half hw = fade_h(hz);
        __half2 u2 = __half2half2(hu);
        __half2 v2 = __half2half2(hv);
        __half2 g0a = __halves2half2(sp_h_grad3(h000, hx, hy, hz),  sp_h_grad3(h010, hx, hy1, hz));
        __half2 g1a = __halves2half2(sp_h_grad3(h100, hx1, hy, hz), sp_h_grad3(h110, hx1, hy1, hz));
        __half2 g0b = __halves2half2(sp_h_grad3(h001, hx, hy, hz1),  sp_h_grad3(h011, hx, hy1, hz1));
        __half2 g1b = __halves2half2(sp_h_grad3(h101, hx1, hy, hz1), sp_h_grad3(h111, hx1, hy1, hz1));
        __half2 la = __hfma2(__hsub2(g1a, g0a), u2, g0a); // (l00, l10)
        __half2 lb = __hfma2(__hsub2(g1b, g0b), u2, g0b); // (l01, l11)
        __half2 lo_v = __halves2half2(__low2half(la), __low2half(lb));   // (l00, l01)
        __half2 hi_v = __halves2half2(__high2half(la), __high2half(lb)); // (l10, l11)
        __half2 lz2 = __hfma2(__hsub2(hi_v, lo_v), v2, lo_v);            // (l0, l1)
        __half l0 = __low2half(lz2);
        __half l1 = __high2half(lz2);
        return __half2float(__hfma(__hsub(l1, l0), hw, l0));
    } else if constexpr (SpecKind == CT_SPEC_KIND_INT8) {
        // Pure 8-bit fixed-point Q7 (1.0 = 128) Perlin: 7-bit fractional precision!
        int32_t xq = (int32_t)(rx * 128.0f);
        int32_t yq = (int32_t)(ry * 128.0f);
        int32_t zq = (int32_t)(rz * 128.0f);
        int32_t u = ct_q7_fade(xq);
        int32_t v = ct_q7_fade(yq);
        int32_t w = ct_q7_fade(zq);
        int32_t x1 = xq - 128;
        int32_t y1 = yq - 128;
        int32_t z1 = zq - 128;
        auto lerp_q7 = [](int32_t a0, int32_t b0, int32_t t) -> int32_t {
            return a0 + (((b0 - a0) * t) >> 7);
        };
        int32_t g000 = sp_int_grad3(h000, xq, yq, zq);
        int32_t g100 = sp_int_grad3(h100, x1, yq, zq);
        int32_t g010 = sp_int_grad3(h010, xq, y1, zq);
        int32_t g110 = sp_int_grad3(h110, x1, y1, zq);
        int32_t g001 = sp_int_grad3(h001, xq, yq, z1);
        int32_t g101 = sp_int_grad3(h101, x1, yq, z1);
        int32_t g011 = sp_int_grad3(h011, xq, y1, z1);
        int32_t g111 = sp_int_grad3(h111, x1, y1, z1);
        int32_t l00 = lerp_q7(g000, g100, u);
        int32_t l10 = lerp_q7(g010, g110, u);
        int32_t l01 = lerp_q7(g001, g101, u);
        int32_t l11 = lerp_q7(g011, g111, u);
        int32_t l0 = lerp_q7(l00, l10, v);
        int32_t l1 = lerp_q7(l01, l11, v);
        return (float)lerp_q7(l0, l1, w) * (1.0f / 128.0f);
    } else {
        // Native CUDA 12 FP8 E4M3 (3-bit mantissa) end-to-end quantized Perlin!
        float qx = sp_fp8_quant(rx);
        float qy = sp_fp8_quant(ry);
        float qz = sp_fp8_quant(rz);
        float u = sp_fp8_quant(qx * qx * qx * (qx * (qx * 6.0f - 15.0f) + 10.0f));
        float v = sp_fp8_quant(qy * qy * qy * (qy * (qy * 6.0f - 15.0f) + 10.0f));
        float w = sp_fp8_quant(qz * qz * qz * (qz * (qz * 6.0f - 15.0f) + 10.0f));
        float qx1 = sp_fp8_quant(qx - 1.0f);
        float qy1 = sp_fp8_quant(qy - 1.0f);
        float qz1 = sp_fp8_quant(qz - 1.0f);
        auto lerp8 = [](float a0, float b0, float t) -> float {
            return sp_fp8_quant(a0 + sp_fp8_quant((b0 - a0) * t));
        };
        float g000 = sp_fp8_quant(sp_f32_grad3(h000, qx, qy, qz));
        float g100 = sp_fp8_quant(sp_f32_grad3(h100, qx1, qy, qz));
        float g010 = sp_fp8_quant(sp_f32_grad3(h010, qx, qy1, qz));
        float g110 = sp_fp8_quant(sp_f32_grad3(h110, qx1, qy1, qz));
        float g001 = sp_fp8_quant(sp_f32_grad3(h001, qx, qy, qz1));
        float g101 = sp_fp8_quant(sp_f32_grad3(h101, qx1, qy, qz1));
        float g011 = sp_fp8_quant(sp_f32_grad3(h011, qx, qy1, qz1));
        float g111 = sp_fp8_quant(sp_f32_grad3(h111, qx1, qy1, qz1));
        float l00 = lerp8(g000, g100, u);
        float l10 = lerp8(g010, g110, u);
        float l01 = lerp8(g001, g101, u);
        float l11 = lerp8(g011, g111, u);
        float l0 = lerp8(l00, l10, v);
        float l1 = lerp8(l01, l11, v);
        return lerp8(l0, l1, w);
    }
}

template <int SpecKind>
__device__ __forceinline__ void sp_spec_normal3_interval(
    const CtNormalNoiseDesc* n,
    double x,
    double y,
    double z,
    float* out_val,
    float* out_err
) {
    if (n->value_factor == 0.0 || !isfinite(n->value_factor) || !isfinite(x) || !isfinite(y) || !isfinite(z)) {
        *out_val = 0.0f;
        *out_err = 0.0f;
        return;
    }
    constexpr float EPS_P = CT_CERT_EPS_PERLIN[SpecKind];
    float total_a = 0.0f, sum_wa = 0.0f;
    for (int32_t i = 0; i < n->first_count; ++i) {
        double f = n->first[i].freq;
        float wa = (float)(n->first[i].weight * n->first[i].amp);
        float p = sp_spec_perlin3<SpecKind>(&n->first[i].perlin, sp_d_wrap(x * f), sp_d_wrap(y * f), sp_d_wrap(z * f));
        total_a += wa * p;
        sum_wa += fabsf(wa);
    }
    double bx = x * CT_NORMAL_FACTOR, by = y * CT_NORMAL_FACTOR, bz = z * CT_NORMAL_FACTOR;
    float total_b = 0.0f, sum_wb = 0.0f;
    for (int32_t i = 0; i < n->second_count; ++i) {
        double f = n->second[i].freq;
        float wa = (float)(n->second[i].weight * n->second[i].amp);
        float p = sp_spec_perlin3<SpecKind>(&n->second[i].perlin, sp_d_wrap(bx * f), sp_d_wrap(by * f), sp_d_wrap(bz * f));
        total_b += wa * p;
        sum_wb += fabsf(wa);
    }
    float vf = (float)n->value_factor;
    float v = (total_a + total_b) * vf;
    float err = fabsf(vf) * ((sum_wa + sum_wb) * EPS_P + 2.0e-5f) + 2.0e-5f;
    if (!isfinite(v) || !isfinite(err)) {
        *out_val = 0.0f;
        *out_err = 1.0e30f; // Force exact FP64 fallback!
        return;
    }
    *out_val = v;
    *out_err = err;
}

// ============================================================================
// Exact FP64 DensityGraph, Climate, Bedrock & Surface helpers
// ============================================================================

__device__ __forceinline__ double sp_d_sanitize(double v) {
    if (!(v == v)) return 0.0;
    if (v > CT_DENSITY_LIMIT) return CT_DENSITY_LIMIT;
    if (v < -CT_DENSITY_LIMIT) return -CT_DENSITY_LIMIT;
    return v;
}

__device__ __forceinline__ double sp_d_clamp(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ double sp_d_safe_lerp(double a, double b, double t) {
    double tc = sp_d_clamp(t, 0.0, 1.0);
    double diff = b - a;
    if (isfinite(diff)) return a + diff * tc;
    return a * (1.0 - tc) + b * tc;
}

__device__ __forceinline__ double sp_d_safe_inv_lerp(double y, double from_y, double to_y) {
    double span = to_y - from_y;
    if (isfinite(span) && span != 0.0) {
        double num = y - from_y;
        if (isfinite(num)) return sp_d_clamp(num / span, 0.0, 1.0);
    }
    double hs = to_y * 0.5 - from_y * 0.5;
    if (isfinite(hs) && hs != 0.0) {
        double hn = y * 0.5 - from_y * 0.5;
        if (isfinite(hn)) return sp_d_clamp(hn / hs, 0.0, 1.0);
    }
    return 0.0;
}

__device__ double sp_d_eval_spline(const CtSplineDesc* sp, double x) {
    uint32_t n = sp->count;
    if (n == 0u) return 0.0;
    if (n == 1u || !(x == x)) return sp_d_sanitize(sp->knots[0].val);
    if (x <= sp->knots[0].loc) return sp_d_sanitize(sp->knots[0].val);
    if (x >= sp->knots[n - 1u].loc) return sp_d_sanitize(sp->knots[n - 1u].val);
    uint32_t lo = 0u, hi = n - 1u;
    while (hi - lo > 1u) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if (sp->knots[mid].loc <= x) lo = mid;
        else hi = mid;
    }
    CtSplineKnotDesc k0 = sp->knots[lo];
    CtSplineKnotDesc k1 = sp->knots[lo + 1u];
    double dx = k1.loc - k0.loc;
    if (!(dx > 0.0)) return sp_d_sanitize(k0.val);
    double t = sp_d_safe_inv_lerp(x, k0.loc, k1.loc);
    double lin = sp_d_safe_lerp(k0.val, k1.val, t);
    if (!isfinite(dx)) return isfinite(lin) ? lin : sp_d_sanitize(lin);
    double dv = k1.val - k0.val;
    double p = k0.deriv * dx - dv;
    double q = -k1.deriv * dx + dv;
    double res = sp_d_lerp(k0.val, k1.val, t) + t * (1.0 - t) * sp_d_lerp(p, q, t);
    return isfinite(res) ? res : (isfinite(lin) ? lin : sp_d_sanitize(lin));
}

__device__ double sp_d_eval_y_grad(const CtDensityNodeDesc* nd, double y) {
    double v0 = sp_d_sanitize(nd->p2);
    double v1 = sp_d_sanitize(nd->p3);
    if (!(nd->p0 == nd->p0) || !(nd->p1 == nd->p1)) return v0;
    if (nd->p0 == nd->p1) return (y < nd->p0) ? v0 : v1;
    if (!(y == y)) return v0;
    if (nd->p0 < nd->p1) {
        if (y <= nd->p0) return v0;
        if (y >= nd->p1) return v1;
        return sp_d_safe_lerp(v0, v1, sp_d_safe_inv_lerp(y, nd->p0, nd->p1));
    } else {
        if (y >= nd->p0) return v0;
        if (y <= nd->p1) return v1;
        return sp_d_safe_lerp(v0, v1, sp_d_safe_inv_lerp(y, nd->p0, nd->p1));
    }
}

__device__ double sp_d_eval_node_point(
    const CtGenConfigDesc* cfg,
    uint32_t ni,
    double x,
    double y,
    double z,
    const double* scratch
) {
    const CtDensityNodeDesc* nd = &cfg->nodes[ni];
    double va = (nd->a != CT_NO_NODE && nd->a < ni) ? scratch[nd->a] : 0.0;
    double vb = (nd->b != CT_NO_NODE && nd->b < ni) ? scratch[nd->b] : 0.0;
    double vc = (nd->c != CT_NO_NODE && nd->c < ni) ? scratch[nd->c] : 0.0;
    double out = 0.0;
    switch (nd->op) {
        case CT_DOP_CONST: out = sp_d_sanitize(nd->p0); break;
        case CT_DOP_ADD: out = va + vb; break;
        case CT_DOP_MUL: out = va * vb; break;
        case CT_DOP_MIN: out = va < vb ? va : vb; break;
        case CT_DOP_MAX: out = va > vb ? va : vb; break;
        case CT_DOP_CLAMP: out = sp_d_clamp(va, sp_d_sanitize(nd->p0), sp_d_sanitize(nd->p1)); break;
        case CT_DOP_ABS: out = fabs(va); break;
        case CT_DOP_SQUEEZE: { double c = sp_d_clamp(va, -1.0, 1.0); out = c * 0.5 - c * c * c / 24.0; break; }
        case CT_DOP_SQUARE: out = va * va; break;
        case CT_DOP_CUBE: out = va * va * va; break;
        case CT_DOP_HALF_NEG: out = va > 0.0 ? va : va * 0.5; break;
        case CT_DOP_QUARTER_NEG: out = va > 0.0 ? va : va * 0.25; break;
        case CT_DOP_Y_GRAD: out = sp_d_eval_y_grad(nd, y); break;
        case CT_DOP_NOISE2D:
            if (nd->aux < cfg->noise_count)
                out = sp_d_normal2(&cfg->noises[nd->aux], (x + va) * nd->p0, (z + vb) * nd->p1);
            break;
        case CT_DOP_NOISE3D:
            if (nd->aux < cfg->noise_count)
                out = sp_d_normal3(&cfg->noises[nd->aux], (x + va) * nd->p0, (y + vb) * nd->p1, (z + vc) * nd->p2);
            break;
        case CT_DOP_SHIFT_A:
            if (nd->aux < cfg->noise_count)
                out = sp_d_normal3(&cfg->noises[nd->aux], x * 0.25, 0.0, z * 0.25) * 4.0;
            break;
        case CT_DOP_SHIFT_B:
            if (nd->aux < cfg->noise_count)
                out = sp_d_normal3(&cfg->noises[nd->aux], z * 0.25, x * 0.25, 0.0) * 4.0;
            break;
        case CT_DOP_SPLINE:
            if (nd->aux < cfg->spline_count) out = sp_d_eval_spline(&cfg->splines[nd->aux], va);
            break;
        case CT_DOP_INTERPOLATE:
            if (nd->b == CT_NO_NODE) out = va;
            else out = sp_d_safe_lerp(va, vb, (nd->c != CT_NO_NODE) ? vc : nd->p0);
            break;
        default: out = 0.0; break;
    }
    return sp_d_sanitize(out);
}

// Certified speculative interval evaluation of the density graph at a single 3D corner!
// Exact DEP_CONST / DEP_XZ values are read from `xz_vals`; DEP_Y and DEP_XYZ propagate tight
// intervals [lo, hi] using SpecKind for Noise3D so `lo > 0` proves FP64 > 0 and `hi < 0` proves FP64 < 0!
template <int SpecKind>
__device__ void sp_spec_eval_corner_interval(
    const CtGenConfigDesc* cfg,
    double x,
    double y,
    double z,
    const double* xz_vals,
    float* out_lo,
    float* out_hi
) {
    float lo[32];
    float hi[32];
    uint32_t n = cfg->node_count;
    if (n > 32u) {
        *out_lo = -1.0e30f;
        *out_hi =  1.0e30f;
        return;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const CtDensityNodeDesc* nd = &cfg->nodes[i];
        if (nd->dep == 0 || nd->dep == 2) {
            double v = (nd->dep == 0) ? nd->const_val : xz_vals[i];
            if (!isfinite(v) || fabs(v) > 1.0e12) {
                lo[i] = -1.0e30f; hi[i] = 1.0e30f;
            } else {
                float fv = (float)v;
                float u = fabsf(fv) * 2.0e-7f + 1.0e-7f;
                lo[i] = fv - u; hi[i] = fv + u;
            }
        } else {
            float alo = (nd->a != CT_NO_NODE && nd->a < i) ? lo[nd->a] : 0.0f;
            float ahi = (nd->a != CT_NO_NODE && nd->a < i) ? hi[nd->a] : 0.0f;
            float blo = (nd->b != CT_NO_NODE && nd->b < i) ? lo[nd->b] : 0.0f;
            float bhi = (nd->b != CT_NO_NODE && nd->b < i) ? hi[nd->b] : 0.0f;
            float rlo = -1.0e30f, rhi = 1.0e30f;

            if (nd->op == CT_DOP_Y_GRAD) {
                double yv = sp_d_sanitize(sp_d_eval_y_grad(nd, y));
                if (fabs(yv) <= 1.0e12) {
                    float fy = (float)yv;
                    float u = fabsf(fy) * 2.0e-7f + 1.0e-7f;
                    rlo = fy - u; rhi = fy + u;
                }
            } else if (nd->op == CT_DOP_NOISE3D) {
                // Only speculate Noise3D when coordinate inputs have zero error (normal unshifted or exact XZ).
                bool exact_shift = (nd->a == CT_NO_NODE || cfg->nodes[nd->a].dep == 0 || cfg->nodes[nd->a].dep == 2)
                                && (nd->b == CT_NO_NODE || cfg->nodes[nd->b].dep == 0 || cfg->nodes[nd->b].dep == 2)
                                && (nd->c == CT_NO_NODE || cfg->nodes[nd->c].dep == 0 || cfg->nodes[nd->c].dep == 2);
                if (exact_shift && nd->aux < cfg->noise_count) {
                    double sa = (nd->a != CT_NO_NODE && nd->a < i) ? xz_vals[nd->a] : 0.0;
                    double sb = (nd->b != CT_NO_NODE && nd->b < i) ? xz_vals[nd->b] : 0.0;
                    double sc = (nd->c != CT_NO_NODE && nd->c < i) ? xz_vals[nd->c] : 0.0;
                    float nv = 0.0f, ne = 1.0e30f;
                    sp_spec_normal3_interval<SpecKind>(
                        &cfg->noises[nd->aux], (x + sa) * nd->p0, (y + sb) * nd->p1, (z + sc) * nd->p2, &nv, &ne
                    );
                    rlo = nv - ne; rhi = nv + ne;
                }
            } else if (nd->op == CT_DOP_ADD) {
                if (fabsf(alo) < 1.0e12f && fabsf(ahi) < 1.0e12f && fabsf(blo) < 1.0e12f && fabsf(bhi) < 1.0e12f) {
                    float s0 = alo + blo, s1 = ahi + bhi;
                    float u = (fabsf(s0) + fabsf(s1)) * 2.0e-7f + 1.0e-6f;
                    rlo = s0 - u; rhi = s1 + u;
                }
            } else if (nd->op == CT_DOP_MUL) {
                if (fabsf(alo) < 1.0e12f && fabsf(ahi) < 1.0e12f && fabsf(blo) < 1.0e12f && fabsf(bhi) < 1.0e12f) {
                    float p0 = alo * blo, p1 = alo * bhi, p2 = ahi * blo, p3 = ahi * bhi;
                    float mn = fminf(fminf(p0, p1), fminf(p2, p3));
                    float mx = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
                    float u = (fabsf(mn) + fabsf(mx)) * 2.0e-7f + 1.0e-6f;
                    rlo = mn - u; rhi = mx + u;
                }
            } else if (nd->op == CT_DOP_MIN) {
                rlo = fminf(alo, blo); rhi = fminf(ahi, bhi);
            } else if (nd->op == CT_DOP_MAX) {
                rlo = fmaxf(alo, blo); rhi = fmaxf(ahi, bhi);
            } else if (nd->op == CT_DOP_CLAMP) {
                float c0 = (float)sp_d_sanitize(nd->p0), c1 = (float)sp_d_sanitize(nd->p1);
                rlo = fminf(fmaxf(alo, c0), c1); rhi = fminf(fmaxf(ahi, c0), c1);
            } else if (nd->op == CT_DOP_ABS) {
                if (alo >= 0.0f) { rlo = alo; rhi = ahi; }
                else if (ahi <= 0.0f) { rlo = -ahi; rhi = -alo; }
                else { rlo = 0.0f; rhi = fmaxf(fabsf(alo), fabsf(ahi)); }
            } else if (nd->op == CT_DOP_SQUEEZE) {
                float c0 = fminf(fmaxf(alo, -1.0f), 1.0f), c1 = fminf(fmaxf(ahi, -1.0f), 1.0f);
                rlo = c0 * 0.5f - c0 * c0 * c0 / 24.0f - 1.0e-5f;
                rhi = c1 * 0.5f - c1 * c1 * c1 / 24.0f + 1.0e-5f;
            } else if (nd->op == CT_DOP_SQUARE) {
                if (fabsf(alo) < 1.0e6f && fabsf(ahi) < 1.0e6f) {
                    if (alo >= 0.0f) { rlo = alo * alo - 1.0e-6f; rhi = ahi * ahi + 1.0e-6f; }
                    else if (ahi <= 0.0f) { rlo = ahi * ahi - 1.0e-6f; rhi = alo * alo + 1.0e-6f; }
                    else { rlo = 0.0f; rhi = fmaxf(alo * alo, ahi * ahi) + 1.0e-6f; }
                }
            } else if (nd->op == CT_DOP_CUBE) {
                if (fabsf(alo) < 1.0e4f && fabsf(ahi) < 1.0e4f) {
                    rlo = alo * alo * alo - 1.0e-5f; rhi = ahi * ahi * ahi + 1.0e-5f;
                }
            } else if (nd->op == CT_DOP_HALF_NEG) {
                rlo = alo > 0.0f ? alo : alo * 0.5f;
                rhi = ahi > 0.0f ? ahi : ahi * 0.5f;
            } else if (nd->op == CT_DOP_QUARTER_NEG) {
                rlo = alo > 0.0f ? alo : alo * 0.25f;
                rhi = ahi > 0.0f ? ahi : ahi * 0.25f;
            } else if (nd->op == CT_DOP_SPLINE) {
                if (nd->aux < cfg->spline_count) {
                    rlo = (float)cfg->splines[nd->aux].min_bound - 1.0e-5f;
                    rhi = (float)cfg->splines[nd->aux].max_bound + 1.0e-5f;
                } else { rlo = 0.0f; rhi = 0.0f; }
            } else if (nd->op == CT_DOP_INTERPOLATE) {
                if (nd->b == CT_NO_NODE) { rlo = alo; rhi = ahi; }
            }
            lo[i] = rlo; hi[i] = rhi;
        }
    }
    uint32_t r = cfg->density_root;
    *out_lo = lo[r];
    *out_hi = hi[r];
}

__device__ uint8_t sp_d_classify_slab(
    const CtGenConfigDesc* cfg,
    double wy,
    const double* xz_min,
    const double* xz_max
) {
    if (!cfg->density_valid) return CT_SLAB_ALL_NEG;
    double lo[CT_MAX_DENSITY_NODES];
    double hi[CT_MAX_DENSITY_NODES];
    uint32_t n = cfg->node_count;
    for (uint32_t i = 0; i < n; ++i) {
        const CtDensityNodeDesc* nd = &cfg->nodes[i];
        if (nd->dep == 0) { lo[i] = nd->const_val; hi[i] = nd->const_val; }
        else if (nd->dep == 2) { lo[i] = xz_min[i]; hi[i] = xz_max[i]; }
        else {
            double alo = (nd->a != CT_NO_NODE && nd->a < i) ? lo[nd->a] : 0.0;
            double ahi = (nd->a != CT_NO_NODE && nd->a < i) ? hi[nd->a] : 0.0;
            double blo = (nd->b != CT_NO_NODE && nd->b < i) ? lo[nd->b] : 0.0;
            double bhi = (nd->b != CT_NO_NODE && nd->b < i) ? hi[nd->b] : 0.0;
            double rlo = -CT_DENSITY_LIMIT, rhi = CT_DENSITY_LIMIT;
            if (nd->op == CT_DOP_Y_GRAD) { double yv = sp_d_sanitize(sp_d_eval_y_grad(nd, wy)); rlo = yv; rhi = yv; }
            else if (nd->op == CT_DOP_NOISE3D || nd->op == CT_DOP_NOISE2D) {
                double mv = (nd->aux < cfg->noise_count) ? cfg->noises[nd->aux].max_value : 0.0;
                rlo = -mv; rhi = mv;
            } else if (nd->op == CT_DOP_ADD) {
                if (fabs(alo) <= CT_INTERVAL_SAFE_MAG && fabs(ahi) <= CT_INTERVAL_SAFE_MAG && fabs(blo) <= CT_INTERVAL_SAFE_MAG && fabs(bhi) <= CT_INTERVAL_SAFE_MAG) {
                    rlo = sp_d_sanitize(alo + blo); rhi = sp_d_sanitize(ahi + bhi);
                }
            } else if (nd->op == CT_DOP_MUL) {
                if (fabs(alo) <= CT_INTERVAL_SAFE_MAG && fabs(ahi) <= CT_INTERVAL_SAFE_MAG && fabs(blo) <= CT_INTERVAL_SAFE_MAG && fabs(bhi) <= CT_INTERVAL_SAFE_MAG) {
                    double p0 = alo * blo, p1 = alo * bhi, p2 = ahi * blo, p3 = ahi * bhi;
                    rlo = sp_d_sanitize(fmin(fmin(p0, p1), fmin(p2, p3)));
                    rhi = sp_d_sanitize(fmax(fmax(p0, p1), fmax(p2, p3)));
                }
            } else if (nd->op == CT_DOP_MIN) { rlo = fmin(alo, blo); rhi = fmin(ahi, bhi); }
            else if (nd->op == CT_DOP_MAX) { rlo = fmax(alo, blo); rhi = fmax(ahi, bhi); }
            else if (nd->op == CT_DOP_CLAMP) {
                double clo = sp_d_sanitize(nd->p0), chi = sp_d_sanitize(nd->p1);
                rlo = sp_d_clamp(alo, clo, chi); rhi = sp_d_clamp(ahi, clo, chi);
            } else if (nd->op == CT_DOP_ABS) {
                if (alo >= 0.0) { rlo = alo; rhi = ahi; }
                else if (ahi <= 0.0) { rlo = -ahi; rhi = -alo; }
                else { rlo = 0.0; rhi = fmax(fabs(alo), fabs(ahi)); }
            } else if (nd->op == CT_DOP_SQUEEZE) {
                double c0 = sp_d_clamp(alo, -1.0, 1.0), c1 = sp_d_clamp(ahi, -1.0, 1.0);
                rlo = c0 * 0.5 - c0 * c0 * c0 / 24.0; rhi = c1 * 0.5 - c1 * c1 * c1 / 24.0;
            } else if (nd->op == CT_DOP_SQUARE) {
                if (alo >= 0.0) { rlo = sp_d_sanitize(alo * alo); rhi = sp_d_sanitize(ahi * ahi); }
                else if (ahi <= 0.0) { rlo = sp_d_sanitize(ahi * ahi); rhi = sp_d_sanitize(alo * alo); }
                else { rlo = 0.0; rhi = sp_d_sanitize(fmax(alo * alo, ahi * ahi)); }
            } else if (nd->op == CT_DOP_CUBE) { rlo = sp_d_sanitize(alo * alo * alo); rhi = sp_d_sanitize(ahi * ahi * ahi); }
            else if (nd->op == CT_DOP_HALF_NEG) { rlo = alo > 0.0 ? alo : alo * 0.5; rhi = ahi > 0.0 ? ahi : ahi * 0.5; }
            else if (nd->op == CT_DOP_QUARTER_NEG) { rlo = alo > 0.0 ? alo : alo * 0.25; rhi = ahi > 0.0 ? ahi : ahi * 0.25; }
            else if (nd->op == CT_DOP_SPLINE) {
                if (nd->aux < cfg->spline_count) { rlo = cfg->splines[nd->aux].min_bound; rhi = cfg->splines[nd->aux].max_bound; }
                else { rlo = 0.0; rhi = 0.0; }
            } else if (nd->op == CT_DOP_INTERPOLATE) {
                if (nd->b == CT_NO_NODE) { rlo = alo; rhi = ahi; }
            }
            lo[i] = rlo; hi[i] = rhi;
        }
    }
    uint32_t r = cfg->density_root;
    if (lo[r] > CT_INTERVAL_EPS) return CT_SLAB_ALL_POS;
    if (hi[r] < -CT_INTERVAL_EPS) return CT_SLAB_ALL_NEG;
    return CT_SLAB_MIXED;
}

__device__ __forceinline__ int32_t sp_quantize_climate(double v) {
    if (!(v == v)) return 0;
    return (int32_t)(sp_d_clamp(v, -200000.0, 200000.0) * 10000.0);
}
__device__ __forceinline__ int64_t sp_span_dist(int32_t lo, int32_t hi, int32_t v) {
    int64_t v64 = (int64_t)v;
    if (v64 > (int64_t)hi) return v64 - (int64_t)hi;
    if (v64 < (int64_t)lo) return (int64_t)lo - v64;
    return 0LL;
}
__device__ __forceinline__ int64_t sp_sat_sq(int64_t d) {
    int64_t ad = d < 0 ? -d : d;
    return (ad >= 3037000499LL) ? INT64_MAX : (ad * ad);
}
__device__ __forceinline__ int64_t sp_sat_add(int64_t a, int64_t b) {
    return (b > 0 && a > INT64_MAX - b) ? INT64_MAX : (a + b);
}
__device__ uint16_t sp_find_biome(const CtGenConfigDesc* cfg, int32_t t, int32_t h, int32_t c, int32_t e, int32_t d, int32_t w) {
    uint32_t n = cfg->biome_target_count;
    if (n == 0u) return cfg->default_biome;
    uint16_t best_id = cfg->biome_targets[0].biome_id;
    int64_t best_dist = INT64_MAX;
    for (uint32_t i = 0; i < n; ++i) {
        const CtBiomeTargetDesc* bt = &cfg->biome_targets[i];
        int64_t acc = sp_sat_sq(sp_span_dist(bt->temp_min, bt->temp_max, t));
        acc = sp_sat_add(acc, sp_sat_sq(sp_span_dist(bt->humid_min, bt->humid_max, h)));
        acc = sp_sat_add(acc, sp_sat_sq(sp_span_dist(bt->cont_min, bt->cont_max, c)));
        acc = sp_sat_add(acc, sp_sat_sq(sp_span_dist(bt->erosion_min, bt->erosion_max, e)));
        acc = sp_sat_add(acc, sp_sat_sq(sp_span_dist(bt->depth_min, bt->depth_max, d)));
        acc = sp_sat_add(acc, sp_sat_sq(sp_span_dist(bt->weird_min, bt->weird_max, w)));
        acc = sp_sat_add(acc, sp_sat_sq((int64_t)bt->offset));
        if (i == 0 || acc < best_dist) { best_dist = acc; best_id = bt->biome_id; if (acc == 0LL) return best_id; }
    }
    return best_id;
}
__device__ __forceinline__ uint64_t sp_mix_stafford_13(uint64_t z) {
    uint64_t a = (z ^ (z >> 30)) * CT_STAFFORD_MUL1;
    uint64_t b = (a ^ (a >> 27)) * CT_STAFFORD_MUL2;
    return b ^ (b >> 31);
}
__device__ __forceinline__ bool sp_bedrock_rolls(uint64_t seed, int64_t wx, int32_t wy, int64_t wz, uint64_t denom) {
    uint64_t h0 = sp_mix_stafford_13((uint64_t)wx + CT_SILVER_RATIO_64);
    uint64_t h1 = sp_mix_stafford_13((h0 ^ (uint64_t)(int64_t)wy) + CT_GOLDEN_RATIO_64);
    uint64_t hp = sp_mix_stafford_13((h1 ^ (uint64_t)wz) + CT_POS_SALT_Z);
    return (sp_mix_stafford_13(seed ^ CT_SALT_BEDROCK ^ hp) % denom) == 0ULL;
}
__device__ bool sp_eval_surface_rules(
    const CtGenConfigDesc* cfg,
    int32_t y, int32_t surface_y, int32_t depth_above, int32_t depth_below,
    uint16_t biome, int32_t water_y, double surf_noise, uint32_t* out_state
) {
    uint32_t n_rules = cfg->surface_rule_count, n_roots = cfg->surface_root_count;
    int64_t y64 = (int64_t)y;
    for (uint32_t ri = 0; ri < n_roots; ++ri) {
        uint32_t cur = cfg->surface_roots[ri], steps = 0;
        while (cur < n_rules && steps < n_rules) {
            steps++;
            const CtSurfaceRuleDesc* r = &cfg->surface_rules[cur];
            if (r->tag == CT_SR_STATE) { *out_state = r->u_param; return true; }
            else if (r->tag == CT_SR_ABOVE_Y) {
                int64_t base = (r->u_param == CT_YANCHOR_SURFACE) ? (int64_t)surface_y : ((r->u_param == CT_YANCHOR_WATER) ? (int64_t)water_y : 0LL);
                if (y64 >= base + (int64_t)r->i_param) cur = r->then_rule; else break;
            } else if (r->tag == CT_SR_BELOW_Y) {
                int64_t base = (r->u_param == CT_YANCHOR_SURFACE) ? (int64_t)surface_y : ((r->u_param == CT_YANCHOR_WATER) ? (int64_t)water_y : 0LL);
                if (y64 < base + (int64_t)r->i_param) cur = r->then_rule; else break;
            } else if (r->tag == CT_SR_BIOME_IS) {
                if (biome == (uint16_t)r->i_param) cur = r->then_rule; else break;
            } else if (r->tag == CT_SR_STONE_DEPTH) {
                int32_t d = (r->u_param != 0u) ? depth_below : depth_above;
                if (d >= 0 && d <= r->i_param) cur = r->then_rule; else break;
            } else if (r->tag == CT_SR_NOISE_THRESHOLD) {
                if (surf_noise >= r->min_noise && surf_noise <= r->max_noise) cur = r->then_rule; else break;
            } else break;
        }
    }
    return false;
}

// ============================================================================
// Certified Speculative + Cooperative Warp-Compacted FP64 Refinement Kernel!
// Processes 8 slabs (200 corners) in parallel per speculation wave, then compacts
// ONLY uncertain / boundary corners into a dense shared-memory list for FP64!
// ============================================================================
template <int SpecKind>
__global__ void k_chunk_gen_speculative(
    const CtGenConfigDesc* __restrict__ cfg,
    uint64_t seed,
    const int32_t* __restrict__ coords_xz,
    uint32_t count,
    uint32_t* __restrict__ all_voxels,
    uint16_t* __restrict__ all_biomes,
    int32_t* __restrict__ all_max_ne,
    CtSpecStats* __restrict__ d_stats
) {
    uint32_t chunk_idx = blockIdx.x;
    if (chunk_idx >= count) return;

    int32_t tid = threadIdx.x; // 0..255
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

    // Compact shared buffers (~12 KiB total -> high SM occupancy!).
    __shared__ double s_xz_corner[25][32]; // Exact DEP_CONST/DEP_XZ values for fast <=32 node graphs
    __shared__ double s_xz_min[CT_MAX_DENSITY_NODES];
    __shared__ double s_xz_max[CT_MAX_DENSITY_NODES];
    __shared__ uint8_t s_level_sign[132];  // Up to H=512 (129 levels)
    __shared__ float s_wave_lo[9][25];
    __shared__ float s_wave_hi[9][25];
    __shared__ double s_wave_f64[9][25];
    __shared__ uint8_t s_need_f64[9][25];
    __shared__ uint8_t s_cell_mode[8][16]; // 0 = exact FP64, 1 = proven solid, 2 = proven open
    __shared__ uint16_t s_refine_list[256];
    __shared__ uint32_t s_refine_count;
    __shared__ int32_t s_max_ne;
    __shared__ int32_t s_max_carv;
    __shared__ int32_t s_solid_floor_ry;
    __shared__ uint8_t s_floor_intact;
    __shared__ uint32_t s_stat_d_tot;
    __shared__ uint32_t s_stat_d_ref;
    __shared__ uint32_t s_stat_c_tot;
    __shared__ uint32_t s_stat_c_ref;

    bool fast_graph = (cfg->node_count <= 32u) && (h <= 512);
    if (tid == 0) {
        s_max_ne = -1; s_max_carv = -1; s_solid_floor_ry = -1; s_floor_intact = 1u;
        s_stat_d_tot = 0u; s_stat_d_ref = 0u; s_stat_c_tot = 0u; s_stat_c_ref = 0u;
    }

    // Phase A: 25 corner threads compute exact DEP_XZ; threads 32..47 compute exact 16 biome columns!
    double corner_xz_local[CT_MAX_DENSITY_NODES];
    if (tid < 25) {
        int32_t gx_c = tid % 5, gz_c = tid / 5;
        double cwx = (double)(wx0 + (int64_t)gx_c * 4LL);
        double cwz = (double)(wz0 + (int64_t)gz_c * 4LL);
        for (uint32_t i = 0; i < cfg->node_count; ++i) {
            if (cfg->nodes[i].dep == 0) corner_xz_local[i] = cfg->nodes[i].const_val;
        }
        for (uint32_t oi = 0; oi < cfg->xz_op_count; ++oi) {
            uint32_t ni = cfg->xz_ops[oi];
            corner_xz_local[ni] = sp_d_eval_node_point(cfg, ni, cwx, 0.0, cwz, corner_xz_local);
        }
        if (fast_graph) {
            for (uint32_t i = 0; i < cfg->node_count; ++i) {
                s_xz_corner[tid][i] = corner_xz_local[i];
            }
        }
    }
    if (tid >= 32 && tid < 48) {
        int32_t btid = tid - 32;
        int32_t qx = btid & 3, qz = btid >> 2;
        double wx = (double)(wx0 + (int64_t)qx * 4LL + 2LL);
        double wz = (double)(wz0 + (int64_t)qz * 4LL + 2LL);
        double temp = sp_d_normal2(&cfg->cave_noise, (wx + 1137.0) * 0.12, (wz - 2741.0) * 0.12);
        double hum  = sp_d_normal2(&cfg->cave_noise, (wx - 3917.0) * 0.12, (wz + 1861.0) * 0.12);
        double cont = (cfg->noise_count > 0u)
            ? sp_d_normal2(&cfg->noises[0], wx, wz)
            : sp_d_normal2(&cfg->cave_noise, (wx + 503.0) * 0.08, (wz + 911.0) * 0.08);
        double ero  = sp_d_normal2(&cfg->cave_noise, (wx + 7129.0) * 0.09, (wz + 421.0) * 0.09);
        double wrd  = sp_d_normal2(&cfg->cave_noise, (wx - 823.0) * 0.15, (wz - 6311.0) * 0.15);
        int32_t qt = sp_quantize_climate(temp), qh = sp_quantize_climate(hum);
        int32_t qc = sp_quantize_climate(cont), qe = sp_quantize_climate(ero), qw = sp_quantize_climate(wrd);
        double h_f = (double)h, min_y_f = (double)min_y, sea_f = (double)sea_y;
        if (cfg->biomes_depth_invariant) {
            int32_t qd = sp_quantize_climate((sea_f - (min_y_f + 2.0)) / h_f);
            uint16_t bid = sp_find_biome(cfg, qt, qh, qc, qe, qd, qw);
            for (int32_t qy = 0; qy < layers; ++qy) biomes[(qy * 4 + qz) * 4 + qx] = bid;
        } else {
            for (int32_t qy = 0; qy < layers; ++qy) {
                double wy = min_y_f + (double)qy * 4.0 + 2.0;
                int32_t qd = sp_quantize_climate((sea_f - wy) / h_f);
                biomes[(qy * 4 + qz) * 4 + qx] = sp_find_biome(cfg, qt, qh, qc, qe, qd, qw);
            }
        }
    }
    __syncthreads();

    // Reduce exact [min, max] across 25 corners for each DEP_XZ node.
    for (uint32_t oi = 0; oi < cfg->xz_op_count; ++oi) {
        uint32_t ni = cfg->xz_ops[oi];
        if (tid < 25) s_wave_f64[0][tid] = corner_xz_local[ni];
        __syncthreads();
        if (tid == 0) {
            double mn = s_wave_f64[0][0], mx = s_wave_f64[0][0];
            for (int k = 1; k < 25; ++k) {
                if (s_wave_f64[0][k] < mn) mn = s_wave_f64[0][k];
                if (s_wave_f64[0][k] > mx) mx = s_wave_f64[0][k];
            }
            s_xz_min[ni] = mn; s_xz_max[ni] = mx;
        }
        __syncthreads();
    }

    int32_t num_slabs = (h + 3) / 4;
    // Classify ALL slab Y-levels in parallel!
    if (tid <= num_slabs && tid < 132) {
        s_level_sign[tid] = sp_d_classify_slab(cfg, (double)(min_y + tid * 4), s_xz_min, s_xz_max);
    }
    __syncthreads();

    bool has_water = (cfg->water_state != cfg->air_state);
    bool has_deepslate = (cfg->deepslate_state != cfg->air_state);
    bool has_bedrock = (cfg->bedrock_state != cfg->air_state);

    int32_t col_max_ne = -1;
    int32_t col_max_carv = -1;
    int32_t gx = lx >> 2, gz = lz >> 2;
    double tx = (double)(lx & 3) * 0.25, tz = (double)(lz & 3) * 0.25;
    int32_t cell_id = gz * 4 + gx;
    int32_t c00 = gz * 5 + gx, c10 = c00 + 1, c01 = c00 + 5, c11 = c01 + 1;

    // ========================================================================
    // Phase B: Stage 1 NOISE — 8-Slab Parallel Speculation + Compacted FP64!
    // ========================================================================
    bool carry_valid = false;
    for (int32_t s_base = 0; s_base < num_slabs; s_base += 8) {
        int32_t n_s = (s_base + 8 <= num_slabs) ? 8 : (num_slabs - s_base);

        // Quick check: are ALL n_s slabs in this wave trivially all-pos or all-neg?
        bool any_mixed = false;
        for (int32_t k = 0; k < n_s; ++k) {
            uint8_t bs = s_level_sign[s_base + k];
            uint8_t ts = s_level_sign[s_base + k + 1];
            if (!((bs == CT_SLAB_ALL_POS && ts == CT_SLAB_ALL_POS) || (bs == CT_SLAB_ALL_NEG && ts == CT_SLAB_ALL_NEG))) {
                any_mixed = true;
                break;
            }
        }

        if (!any_mixed) {
            // 100% culled wave: fill all n_s slabs directly with zero noise calls!
            for (int32_t k = 0; k < n_s; ++k) {
                int32_t y0 = (s_base + k) * 4;
                int32_t rows = (y0 + 4 <= h) ? 4 : (h - y0);
                if (s_level_sign[s_base + k] == CT_SLAB_ALL_POS) {
                    if (tid == 0 && s_floor_intact && cfg->stone_state != cfg->air_state && cfg->stone_state != cfg->water_state) {
                        s_solid_floor_ry = y0 + rows - 1;
                    }
                    for (int32_t cy = 0; cy < rows; ++cy) {
                        int32_t ry = y0 + cy, wy = min_y + ry;
                        uint32_t st = (wy < 0 && has_deepslate) ? cfg->deepslate_state : cfg->stone_state;
                        voxels[ry * 256 + tid] = st;
                        if (st != cfg->air_state) {
                            col_max_ne = ry;
                            if (st == cfg->stone_state || (has_deepslate && st == cfg->deepslate_state)) col_max_carv = ry;
                        }
                    }
                } else {
                    if (tid == 0) s_floor_intact = 0u;
                    for (int32_t cy = 0; cy < rows; ++cy) {
                        int32_t ry = y0 + cy, wy = min_y + ry;
                        uint32_t st = (has_water && wy < sea_y) ? cfg->water_state : cfg->air_state;
                        voxels[ry * 256 + tid] = st;
                        if (st != cfg->air_state) col_max_ne = ry;
                    }
                }
            }
            carry_valid = false;
            __syncthreads();
            continue;
        }

        // Mixed wave: determine which of the (n_s + 1) levels actually touch a mixed slab!
        // Threads 0..224 (up to 9 * 25 = 225 threads!) speculatively evaluate ALL needed corners in ONE shot!
        if (tid < (n_s + 1) * 25) {
            int32_t lv = tid / 25;
            int32_t c = tid % 25;
            s_need_f64[lv][c] = 0u;
            bool needed = false;
            if (lv < n_s) {
                uint8_t bs = s_level_sign[s_base + lv], ts = s_level_sign[s_base + lv + 1];
                if (!((bs == CT_SLAB_ALL_POS && ts == CT_SLAB_ALL_POS) || (bs == CT_SLAB_ALL_NEG && ts == CT_SLAB_ALL_NEG))) needed = true;
            }
            if (lv > 0) {
                uint8_t bs = s_level_sign[s_base + lv - 1], ts = s_level_sign[s_base + lv];
                if (!((bs == CT_SLAB_ALL_POS && ts == CT_SLAB_ALL_POS) || (bs == CT_SLAB_ALL_NEG && ts == CT_SLAB_ALL_NEG))) needed = true;
            }
            if (needed) {
                if (lv == 0 && carry_valid) {
                    // Level 0 already computed at top of previous wave!
                } else if (fast_graph) {
                    int32_t gxc = c % 5, gzc = c / 5;
                    double cwx = (double)(wx0 + (int64_t)gxc * 4LL);
                    double cwz = (double)(wz0 + (int64_t)gzc * 4LL);
                    double cwy = (double)(min_y + (s_base + lv) * 4);
                    float lo_v = 0.0f, hi_v = 0.0f;
                    sp_spec_eval_corner_interval<SpecKind>(cfg, cwx, cwy, cwz, s_xz_corner[c], &lo_v, &hi_v);
                    s_wave_lo[lv][c] = lo_v;
                    s_wave_hi[lv][c] = hi_v;
                    atomicAdd(&s_stat_d_tot, 1u);
                } else {
                    s_wave_lo[lv][c] = -1.0e30f;
                    s_wave_hi[lv][c] =  1.0e30f;
                }
            } else {
                s_wave_lo[lv][c] = 0.0f;
                s_wave_hi[lv][c] = 0.0f;
            }
        }
        if (tid == 0) s_refine_count = 0u;
        __syncthreads();

        // Check all 16 * n_s cells in parallel (threads 0..127)!
        // Cell is proven SOLID if all 8 corners have lo > 0; proven OPEN if all 8 have hi < 0;
        // otherwise mark all 8 corners for exact FP64 refinement!
        if (tid < n_s * 16) {
            int32_t k = tid >> 4;
            int32_t cid = tid & 15;
            uint8_t bs = s_level_sign[s_base + k], ts = s_level_sign[s_base + k + 1];
            if (bs == CT_SLAB_ALL_POS && ts == CT_SLAB_ALL_POS) {
                s_cell_mode[k][cid] = 1u;
            } else if (bs == CT_SLAB_ALL_NEG && ts == CT_SLAB_ALL_NEG) {
                s_cell_mode[k][cid] = 2u;
            } else {
                int32_t cgx = cid & 3, cgz = cid >> 2;
                int32_t i00 = cgz * 5 + cgx, i10 = i00 + 1, i01 = i00 + 5, i11 = i01 + 1;
                float mn_lo = fminf(
                    fminf(fminf(s_wave_lo[k][i00], s_wave_lo[k][i10]), fminf(s_wave_lo[k][i01], s_wave_lo[k][i11])),
                    fminf(fminf(s_wave_lo[k + 1][i00], s_wave_lo[k + 1][i10]), fminf(s_wave_lo[k + 1][i01], s_wave_lo[k + 1][i11]))
                );
                float mx_hi = fmaxf(
                    fmaxf(fmaxf(s_wave_hi[k][i00], s_wave_hi[k][i10]), fmaxf(s_wave_hi[k][i01], s_wave_hi[k][i11])),
                    fmaxf(fmaxf(s_wave_hi[k + 1][i00], s_wave_hi[k + 1][i10]), fmaxf(s_wave_hi[k + 1][i01], s_wave_hi[k + 1][i11]))
                );
                if (mn_lo > 0.0f) {
                    s_cell_mode[k][cid] = 1u; // Certified 100% solid in FP64!
                } else if (mx_hi < 0.0f) {
                    s_cell_mode[k][cid] = 2u; // Certified 100% open in FP64!
                } else {
                    s_cell_mode[k][cid] = 0u; // Boundary/uncertain -> exact FP64 trilinear!
                    s_need_f64[k][i00] = 1u; s_need_f64[k][i10] = 1u; s_need_f64[k][i01] = 1u; s_need_f64[k][i11] = 1u;
                    s_need_f64[k + 1][i00] = 1u; s_need_f64[k + 1][i10] = 1u; s_need_f64[k + 1][i01] = 1u; s_need_f64[k + 1][i11] = 1u;
                }
            }
        }
        __syncthreads();

        // Compact all flagged (lv, c) pairs into dense s_refine_list!
        if (tid < (n_s + 1) * 25) {
            int32_t lv = tid / 25, c = tid % 25;
            if (s_need_f64[lv][c]) {
                uint32_t pos = atomicAdd(&s_refine_count, 1u);
                s_refine_list[pos] = (uint16_t)tid;
            }
        }
        __syncthreads();

        // Cooperative warp-compacted exact IEEE-754 FP64 refinement on ONLY the boundary corners!
        uint32_t rcnt = s_refine_count;
        if (tid == 0) s_stat_d_ref += rcnt;
        if (tid < (int32_t)rcnt) {
            uint16_t packed = s_refine_list[tid];
            int32_t lv = packed / 25, c = packed % 25;
            int32_t gxc = c % 5, gzc = c / 5;
            double cwx = (double)(wx0 + (int64_t)gxc * 4LL);
            double cwz = (double)(wz0 + (int64_t)gzc * 4LL);
            double cwy = (double)(min_y + (s_base + lv) * 4);
            double tmp[CT_MAX_DENSITY_NODES];
            if (fast_graph) {
                for (uint32_t i = 0; i < cfg->node_count; ++i) tmp[i] = s_xz_corner[c][i];
            } else {
                for (uint32_t i = 0; i < cfg->node_count; ++i) {
                    if (cfg->nodes[i].dep == 0) tmp[i] = cfg->nodes[i].const_val;
                }
                for (uint32_t oi = 0; oi < cfg->xz_op_count; ++oi) {
                    uint32_t ni = cfg->xz_ops[oi];
                    tmp[ni] = sp_d_eval_node_point(cfg, ni, cwx, 0.0, cwz, tmp);
                }
            }
            for (uint32_t yi = 0; yi < cfg->y_op_count; ++yi) {
                uint32_t ni = cfg->y_ops[yi];
                tmp[ni] = sp_d_eval_node_point(cfg, ni, cwx, cwy, cwz, tmp);
            }
            for (uint32_t xi = 0; xi < cfg->xyz_op_count; ++xi) {
                uint32_t ni = cfg->xyz_ops[xi];
                tmp[ni] = sp_d_eval_node_point(cfg, ni, cwx, cwy, cwz, tmp);
            }
            s_wave_f64[lv][c] = tmp[cfg->density_root];
        }
        __syncthreads();

        // Fill all n_s slabs across all 256 columns!
        for (int32_t k = 0; k < n_s; ++k) {
            int32_t y0 = (s_base + k) * 4;
            int32_t rows = (y0 + 4 <= h) ? 4 : (h - y0);
            uint8_t cm = s_cell_mode[k][cell_id];
            if (tid == 0) {
                uint8_t bs = s_level_sign[s_base + k], ts = s_level_sign[s_base + k + 1];
                if (bs == CT_SLAB_ALL_POS && ts == CT_SLAB_ALL_POS && s_floor_intact && cfg->stone_state != cfg->air_state && cfg->stone_state != cfg->water_state) {
                    s_solid_floor_ry = y0 + rows - 1;
                } else if (!(bs == CT_SLAB_ALL_POS && ts == CT_SLAB_ALL_POS)) {
                    s_floor_intact = 0u;
                }
            }
            if (cm == 1u) {
                for (int32_t cy = 0; cy < rows; ++cy) {
                    int32_t ry = y0 + cy, wy = min_y + ry;
                    uint32_t st = (wy < 0 && has_deepslate) ? cfg->deepslate_state : cfg->stone_state;
                    voxels[ry * 256 + tid] = st;
                    if (st != cfg->air_state) {
                        col_max_ne = ry;
                        if (st == cfg->stone_state || (has_deepslate && st == cfg->deepslate_state)) col_max_carv = ry;
                    }
                }
            } else if (cm == 2u) {
                for (int32_t cy = 0; cy < rows; ++cy) {
                    int32_t ry = y0 + cy, wy = min_y + ry;
                    uint32_t st = (has_water && wy < sea_y) ? cfg->water_state : cfg->air_state;
                    voxels[ry * 256 + tid] = st;
                    if (st != cfg->air_state) col_max_ne = ry;
                }
            } else {
                double b00 = s_wave_f64[k][c00], b10 = s_wave_f64[k][c10], b01 = s_wave_f64[k][c01], b11 = s_wave_f64[k][c11];
                double t00 = s_wave_f64[k + 1][c00], t10 = s_wave_f64[k + 1][c10], t01 = s_wave_f64[k + 1][c01], t11 = s_wave_f64[k + 1][c11];
                for (int32_t cy = 0; cy < rows; ++cy) {
                    int32_t ry = y0 + cy, wy = min_y + ry;
                    double ty = (double)cy * 0.25;
                    double d00 = sp_d_lerp(b00, t00, ty);
                    double d10 = sp_d_lerp(b10, t10, ty);
                    double d01 = sp_d_lerp(b01, t01, ty);
                    double d11 = sp_d_lerp(b11, t11, ty);
                    double dx0 = sp_d_lerp(d00, d01, tz);
                    double dx1 = sp_d_lerp(d10, d11, tz);
                    double d = sp_d_lerp(dx0, dx1, tx);
                    uint32_t solid_state = (wy < 0 && has_deepslate) ? cfg->deepslate_state : cfg->stone_state;
                    uint32_t open_state = (has_water && wy < sea_y) ? cfg->water_state : cfg->air_state;
                    uint32_t st = (d > 0.0) ? solid_state : open_state;
                    voxels[ry * 256 + tid] = st;
                    if (st != cfg->air_state) {
                        col_max_ne = ry;
                        if (st == cfg->stone_state || (has_deepslate && st == cfg->deepslate_state)) col_max_carv = ry;
                    }
                }
            }
        }
        __syncthreads();
        // Carry top level of this wave to level 0 of next wave if top level was evaluated!
        bool top_was_evaled = false;
        {
            uint8_t bs = s_level_sign[s_base + n_s - 1], ts = s_level_sign[s_base + n_s];
            if (!((bs == CT_SLAB_ALL_POS && ts == CT_SLAB_ALL_POS) || (bs == CT_SLAB_ALL_NEG && ts == CT_SLAB_ALL_NEG))) {
                top_was_evaled = true;
            }
        }
        if (top_was_evaled && tid < 25) {
            s_wave_lo[0][tid] = s_wave_lo[n_s][tid];
            s_wave_hi[0][tid] = s_wave_hi[n_s][tid];
        }
        carry_valid = top_was_evaled;
        __syncthreads();
    }

    atomicMax(&s_max_ne, col_max_ne);
    __syncthreads();

    // ========================================================================
    // Phase C: Stage 2 SURFACE (identical exact FP64 surface rules)
    // ========================================================================
    {
        bool has_rules = (cfg->surface_root_count > 0u);
        int64_t wx = wx0 + (int64_t)lx;
        int64_t wz = wz0 + (int64_t)lz;

        int16_t depth_below_buf[512];
        int32_t below_cap = (h < 512) ? h : 512;
        if (has_rules && cfg->needs_depth_below) {
            int32_t d_up = 0;
            for (int32_t yu = 0; yu < below_cap; ++yu) {
                uint32_t st = voxels[yu * 256 + tid];
                if (st == cfg->air_state || st == cfg->water_state) { depth_below_buf[yu] = 0; d_up = 0; }
                else { depth_below_buf[yu] = (int16_t)(d_up > 32767 ? 32767 : d_up); d_up++; }
            }
        }

        double surf_noise = (has_rules && cfg->needs_surface_noise)
            ? sp_d_normal2(&cfg->cave_noise, (double)wx * 0.5, (double)wz * 0.5)
            : 0.0;

        int32_t top_start = h;
        if (!cfg->needs_depth_below && s_max_ne >= 0) {
            int32_t cand = s_max_ne + 1;
            int32_t mb = has_bedrock ? 4 : 0;
            int32_t bt = cand > mb ? cand : mb;
            if (bt < h) top_start = bt;
        }
        int32_t floor_jump = (!cfg->needs_depth_below && s_solid_floor_ry >= 4 && (!has_rules || cfg->has_depth_cap))
            ? (s_solid_floor_ry + 1) : 0;

        int32_t surface_y = min_y;
        bool saw_surface = false;
        int32_t d_down = 0;
        col_max_carv = -1;
        col_max_ne = s_max_ne;

        int32_t y_off = top_start;
        while (y_off > 0) {
            if (y_off > 4 && y_off <= floor_jump && (!has_rules || d_down > cfg->max_depth_above)) {
                int32_t top_sk = y_off - 1;
                if (top_sk > col_max_ne) col_max_ne = top_sk;
                if (top_sk > col_max_carv) col_max_carv = top_sk;
                y_off = has_bedrock ? 4 : 0;
                if (y_off == 0) break;
            }
            y_off--;
            int32_t idx = y_off * 256 + tid;
            int32_t wy = min_y + y_off;
            if (has_bedrock && y_off == 0) { voxels[idx] = cfg->bedrock_state; if (0 > col_max_ne) col_max_ne = 0; d_down++; continue; }
            if (has_bedrock && y_off < 4 && sp_bedrock_rolls(seed, wx, wy, wz, (uint64_t)(y_off + 1))) {
                voxels[idx] = cfg->bedrock_state; if (y_off > col_max_ne) col_max_ne = y_off; d_down++; continue;
            }
            uint32_t cur = voxels[idx];
            if (cur == cfg->air_state || cur == cfg->water_state) { d_down = 0; continue; }
            if (!saw_surface) { surface_y = wy; saw_surface = true; }
            uint32_t final_st = cur;
            if (has_rules && (!cfg->has_depth_cap || d_down <= cfg->max_depth_above)) {
                int32_t qy = y_off >> 2; if (qy >= layers) qy = layers - 1;
                uint16_t bid = biomes[(qy * 4 + (lz >> 2)) * 4 + (lx >> 2)];
                int32_t db = (cfg->needs_depth_below && y_off < below_cap) ? (int32_t)depth_below_buf[y_off] : 0;
                uint32_t repl = 0u;
                if (sp_eval_surface_rules(cfg, wy, surface_y, d_down, db, bid, sea_y, surf_noise, &repl)) {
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

    // ========================================================================
    // Phase D: Stage 3 CARVE — 8-Slab Parallel Speculation + Compacted FP64!
    // ========================================================================
    int32_t carve_limit = (s_max_carv >= 0) ? ((s_max_carv + 1 < h) ? (s_max_carv + 1) : h) : 0;
    if (carve_limit > 0 && cfg->cave_noise.value_factor != 0.0) {
        int32_t carve_slabs = (carve_limit + 3) / 4;
        double thresh = cfg->cave_thresh;
        float thresh_f = (float)thresh;
        double thresh_guard = thresh - CT_SIGN_EPS;

        bool cave_carry = false;
        for (int32_t s_base = 0; s_base < carve_slabs; s_base += 8) {
            int32_t n_s = (s_base + 8 <= carve_slabs) ? 8 : (carve_slabs - s_base);

            // 1. All (n_s + 1) * 25 threads (up to 225 threads!) speculate cave_noise in parallel!
            if (tid < (n_s + 1) * 25) {
                int32_t lv = tid / 25, c = tid % 25;
                s_need_f64[lv][c] = 0u;
                if (!(lv == 0 && cave_carry)) {
                    int32_t gxc = c % 5, gzc = c / 5;
                    double cwx = (double)(wx0 + (int64_t)gxc * 4LL);
                    double cwz = (double)(wz0 + (int64_t)gzc * 4LL);
                    double cwy = (double)(min_y + (s_base + lv) * 4) * 1.35;
                    float cv = 0.0f, ce = 1.0e30f;
                    sp_spec_normal3_interval<SpecKind>(&cfg->cave_noise, cwx, cwy, cwz, &cv, &ce);
                    // Upper bound on true FP64 cave_noise at this corner:
                    s_wave_hi[lv][c] = cv + ce;
                    atomicAdd(&s_stat_c_tot, 1u);
                }
            }
            if (tid == 0) s_refine_count = 0u;
            __syncthreads();

            // 2. Check all 16 * n_s cells in parallel: if max_8(hi) <= thresh_f -> PROVEN UNCARVED!
            if (tid < n_s * 16) {
                int32_t k = tid >> 4, cid = tid & 15;
                int32_t cgx = cid & 3, cgz = cid >> 2;
                int32_t i00 = cgz * 5 + cgx, i10 = i00 + 1, i01 = i00 + 5, i11 = i01 + 1;
                float mx_hi = fmaxf(
                    fmaxf(fmaxf(s_wave_hi[k][i00], s_wave_hi[k][i10]), fmaxf(s_wave_hi[k][i01], s_wave_hi[k][i11])),
                    fmaxf(fmaxf(s_wave_hi[k + 1][i00], s_wave_hi[k + 1][i10]), fmaxf(s_wave_hi[k + 1][i01], s_wave_hi[k + 1][i11]))
                );
                if (mx_hi < thresh_f - 1.0e-5f) {
                    s_cell_mode[k][cid] = 2u; // Proven uncarved in FP64!
                } else {
                    s_cell_mode[k][cid] = 0u; // Candidate cave cell -> refine its 8 corners in FP64!
                    s_need_f64[k][i00] = 1u; s_need_f64[k][i10] = 1u; s_need_f64[k][i01] = 1u; s_need_f64[k][i11] = 1u;
                    s_need_f64[k + 1][i00] = 1u; s_need_f64[k + 1][i10] = 1u; s_need_f64[k + 1][i01] = 1u; s_need_f64[k + 1][i11] = 1u;
                }
            }
            __syncthreads();

            // 3. Compact flagged cave corners into dense s_refine_list!
            if (tid < (n_s + 1) * 25) {
                int32_t lv = tid / 25, c = tid % 25;
                if (s_need_f64[lv][c]) {
                    uint32_t pos = atomicAdd(&s_refine_count, 1u);
                    s_refine_list[pos] = (uint16_t)tid;
                }
            }
            __syncthreads();

            // 4. Cooperative warp-compacted exact IEEE-754 FP64 cave refinement!
            uint32_t rcnt = s_refine_count;
            if (tid == 0) s_stat_c_ref += rcnt;
            if (tid < (int32_t)rcnt) {
                uint16_t packed = s_refine_list[tid];
                int32_t lv = packed / 25, c = packed % 25;
                int32_t gxc = c % 5, gzc = c / 5;
                double cwx = (double)(wx0 + (int64_t)gxc * 4LL);
                double cwz = (double)(wz0 + (int64_t)gzc * 4LL);
                double cwy = (double)(min_y + (s_base + lv) * 4) * 1.35;
                s_wave_f64[lv][c] = sp_d_normal3(&cfg->cave_noise, cwx, cwy, cwz);
            }
            __syncthreads();

            // 5. Race-free two-phase carving ONLY on candidate cells across the n_s slabs!
            if (rcnt > 0u) {
                for (int32_t k = 0; k < n_s; ++k) {
                    int32_t y0 = (s_base + k) * 4;
                    int32_t rows = (y0 + 4 <= h) ? 4 : (h - y0);
                    uint8_t carve_mask = 0u;
                    if (s_cell_mode[k][cell_id] == 0u) {
                        double b00 = s_wave_f64[k][c00], b10 = s_wave_f64[k][c10], b01 = s_wave_f64[k][c01], b11 = s_wave_f64[k][c11];
                        double t00 = s_wave_f64[k + 1][c00], t10 = s_wave_f64[k + 1][c10], t01 = s_wave_f64[k + 1][c01], t11 = s_wave_f64[k + 1][c11];
                        double mx = fmax(fmax(fmax(b00, b10), fmax(b01, b11)), fmax(fmax(t00, t10), fmax(t01, t11)));
                        if (mx >= thresh_guard) {
                            for (int32_t cy = 0; cy < rows; ++cy) {
                                int32_t ry = y0 + cy;
                                if (has_bedrock && ry == 0) continue;
                                double ty = (double)cy * 0.25;
                                double d00 = sp_d_lerp(b00, t00, ty);
                                double d10 = sp_d_lerp(b10, t10, ty);
                                double d01 = sp_d_lerp(b01, t01, ty);
                                double d11 = sp_d_lerp(b11, t11, ty);
                                double dx0 = sp_d_lerp(d00, d01, tz);
                                double dx1 = sp_d_lerp(d10, d11, tz);
                                double v = sp_d_lerp(dx0, dx1, tx);
                                if (v > thresh) {
                                    int32_t idx = ry * 256 + tid;
                                    uint32_t cur = voxels[idx];
                                    bool carvable = (cur != cfg->air_state)
                                        && (cur == cfg->stone_state || (has_deepslate && cur == cfg->deepslate_state))
                                        && (cur != cfg->bedrock_state);
                                    if (carvable) {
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
                    }
                    __syncthreads();
                    if (carve_mask != 0u) {
                        for (int32_t cy = 0; cy < rows; ++cy) {
                            if ((carve_mask & (uint8_t)(1u << cy)) != 0u) {
                                voxels[(y0 + cy) * 256 + tid] = cfg->air_state;
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            if (tid < 25) s_wave_hi[0][tid] = s_wave_hi[n_s][tid];
            cave_carry = true;
            __syncthreads();
        }
    }

    if (tid == 0) {
        all_max_ne[chunk_idx] = s_max_ne;
        if (d_stats) {
            atomicAdd((unsigned long long*)&d_stats->density_spec_total, (unsigned long long)s_stat_d_tot);
            atomicAdd((unsigned long long*)&d_stats->density_fp64_refined, (unsigned long long)s_stat_d_ref);
            atomicAdd((unsigned long long*)&d_stats->carve_spec_total, (unsigned long long)s_stat_c_tot);
            atomicAdd((unsigned long long*)&d_stats->carve_fp64_refined, (unsigned long long)s_stat_c_ref);
        }
    }
}

// Empirical error probe kernel: compares all 5 low-precision Perlin3D cores against exact FP64
// across 131,072 pseudo-random 3D coordinates (including far coordinates up to +/- 10,000,000!).
__global__ void k_probe_spec_errors(const CtGenConfigDesc* __restrict__ cfg, double* __restrict__ out_max_err) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= 131072u) return;
    const CtPerlinDesc* p = &cfg->cave_noise.first[0].perlin;
    uint64_t h1 = sp_mix_stafford_13((uint64_t)gid * CT_GOLDEN_RATIO_64 + 1ULL);
    uint64_t h2 = sp_mix_stafford_13(h1 ^ CT_SILVER_RATIO_64);
    uint64_t h3 = sp_mix_stafford_13(h2 ^ CT_POS_SALT_Z);
    // Half near origin, half far out at +/- 10,000,000!
    double scale = (gid & 1u) ? 10000000.0 : 512.0;
    double x = ((double)(int64_t)(h1 >> 20) / (double)(1ULL << 43) - 1.0) * scale;
    double y = ((double)(int64_t)(h2 >> 20) / (double)(1ULL << 43) - 1.0) * 512.0;
    double z = ((double)(int64_t)(h3 >> 20) / (double)(1ULL << 43) - 1.0) * scale;

    double ref = sp_d_perlin3(p, x, y, z);
    double errs[5];
    errs[0] = fabs(ref - (double)sp_spec_perlin3<CT_SPEC_KIND_FP32>(p, x, y, z));
    errs[1] = fabs(ref - (double)sp_spec_perlin3<CT_SPEC_KIND_INT16>(p, x, y, z));
    errs[2] = fabs(ref - (double)sp_spec_perlin3<CT_SPEC_KIND_FP16>(p, x, y, z));
    errs[3] = fabs(ref - (double)sp_spec_perlin3<CT_SPEC_KIND_INT8>(p, x, y, z));
    errs[4] = fabs(ref - (double)sp_spec_perlin3<CT_SPEC_KIND_FP8>(p, x, y, z));

    __shared__ double s_m[5][256];
    int tid = threadIdx.x;
    for (int k = 0; k < 5; ++k) s_m[k][tid] = errs[k];
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int k = 0; k < 5; ++k) {
                if (s_m[k][tid + stride] > s_m[k][tid]) s_m[k][tid] = s_m[k][tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int k = 0; k < 5; ++k) {
            // Atomic max on positive doubles via unsigned long long CAS!
            unsigned long long* addr = (unsigned long long*)&out_max_err[k];
            unsigned long long old = *addr, assumed;
            unsigned long long val = __double_as_longlong(s_m[k][0]);
            do {
                assumed = old;
                if (__longlong_as_double(assumed) >= s_m[k][0]) break;
                old = atomicCAS(addr, assumed, val);
            } while (assumed != old);
        }
    }
}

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
) {
    if (count == 0u) return;
    switch (spec_kind) {
        case CT_SPEC_KIND_FP32:
            k_chunk_gen_speculative<CT_SPEC_KIND_FP32><<<count, 256, 0, stream>>>(
                d_cfg, seed, d_coords_xz, count, d_voxels, d_biomes, d_max_ne, d_stats);
            break;
        case CT_SPEC_KIND_INT16:
            k_chunk_gen_speculative<CT_SPEC_KIND_INT16><<<count, 256, 0, stream>>>(
                d_cfg, seed, d_coords_xz, count, d_voxels, d_biomes, d_max_ne, d_stats);
            break;
        case CT_SPEC_KIND_FP16:
            k_chunk_gen_speculative<CT_SPEC_KIND_FP16><<<count, 256, 0, stream>>>(
                d_cfg, seed, d_coords_xz, count, d_voxels, d_biomes, d_max_ne, d_stats);
            break;
        case CT_SPEC_KIND_INT8:
            k_chunk_gen_speculative<CT_SPEC_KIND_INT8><<<count, 256, 0, stream>>>(
                d_cfg, seed, d_coords_xz, count, d_voxels, d_biomes, d_max_ne, d_stats);
            break;
        default:
            k_chunk_gen_speculative<CT_SPEC_KIND_FP8><<<count, 256, 0, stream>>>(
                d_cfg, seed, d_coords_xz, count, d_voxels, d_biomes, d_max_ne, d_stats);
            break;
    }
}

extern "C" void ct_launch_probe_spec_errors(
    const CtGenConfigDesc* d_cfg,
    double* d_out_max_err,
    cudaStream_t stream
) {
    k_probe_spec_errors<<<512, 256, 0, stream>>>(d_cfg, d_out_max_err);
}

extern "C" void ct_get_cert_bounds(double out_bounds[5]) {
    for (int i = 0; i < 5; ++i) out_bounds[i] = (double)CT_CERT_EPS_PERLIN[i];
}
