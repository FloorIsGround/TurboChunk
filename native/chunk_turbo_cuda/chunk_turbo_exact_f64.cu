#include "chunk_turbo_cuda.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// Exact IEEE-754 FP64 Fused Chunk Generation Kernel (compiled with --fmad=false)
// Guarantees 100% bit-for-bit BLAKE3 parity with Blood `worldgen.stage_noise`,
// `stage_surface`, and `stage_carve`!
// ============================================================================

#define CT_SLAB_MIXED   0
#define CT_SLAB_ALL_POS 1
#define CT_SLAB_ALL_NEG 2

#define CT_WRAP_PERIOD     33554432.0
#define CT_NORMAL_FACTOR   1.0181268882175227
#define CT_DENSITY_LIMIT   1.0e100
#define CT_SIGN_EPS        1.0e-12
#define CT_INTERVAL_EPS    1.0e-9
#define CT_INTERVAL_SAFE_MAG 1.0e12

#define CT_GOLDEN_RATIO_64 0x9E3779B97F4A7C15ULL
#define CT_SILVER_RATIO_64 0x6A09E667F3BCC909ULL
#define CT_STAFFORD_MUL1   0xBF58476D1CE4E5B9ULL
#define CT_STAFFORD_MUL2   0x94D049BB133111EBULL
#define CT_SALT_BEDROCK    0x424544523C6EF372ULL
#define CT_POS_SALT_Z      0x165667B19E3779F9ULL

__device__ __forceinline__ double ct_d_fade(double t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

__device__ __forceinline__ double ct_d_lerp(double a, double b, double t) {
    return a + (b - a) * t;
}

__device__ __forceinline__ double ct_d_wrap(double v) {
    if (v > -16777216.0 && v < 16777216.0) return v;
    if (!isfinite(v)) return 0.0;
    double w = v - floor(v / CT_WRAP_PERIOD + 0.5) * CT_WRAP_PERIOD;
    return isfinite(w) ? w : 0.0;
}

__device__ __forceinline__ double ct_d_safe_coord(double v, double off) {
    double wv = (v > -CT_WRAP_PERIOD && v < CT_WRAP_PERIOD) ? v : ct_d_wrap(v);
    double d = wv + off;
    return isfinite(d) ? d : 0.0;
}

__device__ __forceinline__ double ct_d_grad2(uint8_t hash, double x, double z) {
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

__device__ __forceinline__ double ct_d_grad3(uint8_t hash, double x, double y, double z) {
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

__device__ __forceinline__ double ct_d_perlin2(const CtPerlinDesc* p, double x, double z) {
    if (!p->offsets_2d_finite || !isfinite(x) || !isfinite(z)) return 0.0;
    double dx = ct_d_safe_coord(x, p->xo);
    double dz = ct_d_safe_coord(z, p->zo);
    double fx = floor(dx);
    double fz = floor(dz);
    uint32_t xi0 = (uint32_t)(((int64_t)fx) & 255LL);
    uint32_t zi0 = (uint32_t)(((int64_t)fz) & 255LL);
    uint32_t zi1 = (zi0 + 1u) & 255u;
    double rx = dx - fx;
    double rz = dz - fz;
    double u = ct_d_fade(rx);
    double w = ct_d_fade(rz);
    uint32_t a = p->perm512[xi0];
    uint32_t b = p->perm512[xi0 + 1u];
    double x0 = ct_d_lerp(ct_d_grad2(p->perm512[a + zi0], rx, rz), ct_d_grad2(p->perm512[b + zi0], rx - 1.0, rz), u);
    double x1 = ct_d_lerp(ct_d_grad2(p->perm512[a + zi1], rx, rz - 1.0), ct_d_grad2(p->perm512[b + zi1], rx - 1.0, rz - 1.0), u);
    return ct_d_lerp(x0, x1, w);
}

__device__ __forceinline__ double ct_d_perlin3(const CtPerlinDesc* p, double x, double y, double z) {
    if (!p->offsets_3d_finite || !isfinite(x) || !isfinite(y) || !isfinite(z)) return 0.0;
    double dx = ct_d_safe_coord(x, p->xo);
    double dy = ct_d_safe_coord(y, p->yo);
    double dz = ct_d_safe_coord(z, p->zo);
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
    double u = ct_d_fade(rx);
    double v = ct_d_fade(ry);
    double w = ct_d_fade(rz);
    uint32_t a = p->perm512[xi0];
    uint32_t b = p->perm512[xi0 + 1u];
    uint32_t aa = p->perm512[a + yi0];
    uint32_t ab = p->perm512[a + yi1];
    uint32_t ba = p->perm512[b + yi0];
    uint32_t bb = p->perm512[b + yi1];
    double g000 = ct_d_grad3(p->perm512[aa + zi0], rx, ry, rz);
    double g100 = ct_d_grad3(p->perm512[ba + zi0], rx - 1.0, ry, rz);
    double g010 = ct_d_grad3(p->perm512[ab + zi0], rx, ry - 1.0, rz);
    double g110 = ct_d_grad3(p->perm512[bb + zi0], rx - 1.0, ry - 1.0, rz);
    double g001 = ct_d_grad3(p->perm512[aa + zi1], rx, ry, rz - 1.0);
    double g101 = ct_d_grad3(p->perm512[ba + zi1], rx - 1.0, ry, rz - 1.0);
    double g011 = ct_d_grad3(p->perm512[ab + zi1], rx, ry - 1.0, rz - 1.0);
    double g111 = ct_d_grad3(p->perm512[bb + zi1], rx - 1.0, ry - 1.0, rz - 1.0);
    double l00 = ct_d_lerp(g000, g100, u);
    double l10 = ct_d_lerp(g010, g110, u);
    double l01 = ct_d_lerp(g001, g101, u);
    double l11 = ct_d_lerp(g011, g111, u);
    double l0 = ct_d_lerp(l00, l10, v);
    double l1 = ct_d_lerp(l01, l11, v);
    return ct_d_lerp(l0, l1, w);
}

__device__ double ct_d_octave2(const CtOctaveEntryDesc* octs, int32_t count, double x, double z) {
    if (count <= 0 || !isfinite(x) || !isfinite(z)) return 0.0;
    double total = 0.0;
    for (int32_t i = 0; i < count; ++i) {
        double f = octs[i].freq;
        double sx = ct_d_wrap(x * f);
        double sz = ct_d_wrap(z * f);
        double term = octs[i].weight * ct_d_perlin2(&octs[i].perlin, sx, sz) * octs[i].amp;
        if (isfinite(term)) {
            double nt = total + term;
            if (isfinite(nt)) total = nt;
        }
    }
    return isfinite(total) ? total : 0.0;
}

__device__ double ct_d_octave3(const CtOctaveEntryDesc* octs, int32_t count, double x, double y, double z) {
    if (count <= 0 || !isfinite(x) || !isfinite(y) || !isfinite(z)) return 0.0;
    double total = 0.0;
    for (int32_t i = 0; i < count; ++i) {
        double f = octs[i].freq;
        double sx = ct_d_wrap(x * f);
        double sy = ct_d_wrap(y * f);
        double sz = ct_d_wrap(z * f);
        double term = octs[i].weight * ct_d_perlin3(&octs[i].perlin, sx, sy, sz) * octs[i].amp;
        if (isfinite(term)) {
            double nt = total + term;
            if (isfinite(nt)) total = nt;
        }
    }
    return isfinite(total) ? total : 0.0;
}

__device__ __forceinline__ double ct_d_normal2(const CtNormalNoiseDesc* n, double x, double z) {
    if (n->value_factor == 0.0 || !isfinite(n->value_factor) || !isfinite(x) || !isfinite(z)) return 0.0;
    double a = ct_d_octave2(n->first, n->first_count, x, z);
    double b = ct_d_octave2(n->second, n->second_count, x * CT_NORMAL_FACTOR, z * CT_NORMAL_FACTOR);
    double out = (a + b) * n->value_factor;
    return isfinite(out) ? out : 0.0;
}

__device__ __forceinline__ double ct_d_normal3(const CtNormalNoiseDesc* n, double x, double y, double z) {
    if (n->value_factor == 0.0 || !isfinite(n->value_factor) || !isfinite(x) || !isfinite(y) || !isfinite(z)) return 0.0;
    double a = ct_d_octave3(n->first, n->first_count, x, y, z);
    double b = ct_d_octave3(n->second, n->second_count, x * CT_NORMAL_FACTOR, y * CT_NORMAL_FACTOR, z * CT_NORMAL_FACTOR);
    double out = (a + b) * n->value_factor;
    return isfinite(out) ? out : 0.0;
}

__device__ __forceinline__ double ct_d_sanitize(double v) {
    if (!(v == v)) return 0.0;
    if (v > CT_DENSITY_LIMIT) return CT_DENSITY_LIMIT;
    if (v < -CT_DENSITY_LIMIT) return -CT_DENSITY_LIMIT;
    return v;
}

__device__ __forceinline__ double ct_d_clamp(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ double ct_d_safe_lerp(double a, double b, double t) {
    double tc = ct_d_clamp(t, 0.0, 1.0);
    double diff = b - a;
    if (isfinite(diff)) return a + diff * tc;
    return a * (1.0 - tc) + b * tc;
}

__device__ __forceinline__ double ct_d_safe_inv_lerp(double y, double from_y, double to_y) {
    double span = to_y - from_y;
    if (isfinite(span) && span != 0.0) {
        double num = y - from_y;
        if (isfinite(num)) return ct_d_clamp(num / span, 0.0, 1.0);
    }
    double hs = to_y * 0.5 - from_y * 0.5;
    if (isfinite(hs) && hs != 0.0) {
        double hn = y * 0.5 - from_y * 0.5;
        if (isfinite(hn)) return ct_d_clamp(hn / hs, 0.0, 1.0);
    }
    return 0.0;
}

__device__ double ct_d_eval_spline(const CtSplineDesc* sp, double x) {
    uint32_t n = sp->count;
    if (n == 0u) return 0.0;
    if (n == 1u || !(x == x)) return ct_d_sanitize(sp->knots[0].val);
    if (x <= sp->knots[0].loc) return ct_d_sanitize(sp->knots[0].val);
    if (x >= sp->knots[n - 1u].loc) return ct_d_sanitize(sp->knots[n - 1u].val);
    uint32_t lo = 0u, hi = n - 1u;
    while (hi - lo > 1u) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if (sp->knots[mid].loc <= x) lo = mid;
        else hi = mid;
    }
    CtSplineKnotDesc k0 = sp->knots[lo];
    CtSplineKnotDesc k1 = sp->knots[lo + 1u];
    double dx = k1.loc - k0.loc;
    if (!(dx > 0.0)) return ct_d_sanitize(k0.val);
    double t = ct_d_safe_inv_lerp(x, k0.loc, k1.loc);
    double lin = ct_d_safe_lerp(k0.val, k1.val, t);
    if (!isfinite(dx)) return isfinite(lin) ? lin : ct_d_sanitize(lin);
    double dv = k1.val - k0.val;
    double p = k0.deriv * dx - dv;
    double q = -k1.deriv * dx + dv;
    double res = ct_d_lerp(k0.val, k1.val, t) + t * (1.0 - t) * ct_d_lerp(p, q, t);
    return isfinite(res) ? res : (isfinite(lin) ? lin : ct_d_sanitize(lin));
}

__device__ double ct_d_eval_y_grad(const CtDensityNodeDesc* nd, double y) {
    double v0 = ct_d_sanitize(nd->p2);
    double v1 = ct_d_sanitize(nd->p3);
    if (!(nd->p0 == nd->p0) || !(nd->p1 == nd->p1)) return v0;
    if (nd->p0 == nd->p1) return (y < nd->p0) ? v0 : v1;
    if (!(y == y)) return v0;
    if (nd->p0 < nd->p1) {
        if (y <= nd->p0) return v0;
        if (y >= nd->p1) return v1;
        return ct_d_safe_lerp(v0, v1, ct_d_safe_inv_lerp(y, nd->p0, nd->p1));
    } else {
        if (y >= nd->p0) return v0;
        if (y <= nd->p1) return v1;
        return ct_d_safe_lerp(v0, v1, ct_d_safe_inv_lerp(y, nd->p0, nd->p1));
    }
}

__device__ double ct_d_eval_node_point(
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
        case CT_DOP_CONST: out = ct_d_sanitize(nd->p0); break;
        case CT_DOP_ADD: out = va + vb; break;
        case CT_DOP_MUL: out = va * vb; break;
        case CT_DOP_MIN: out = va < vb ? va : vb; break;
        case CT_DOP_MAX: out = va > vb ? va : vb; break;
        case CT_DOP_CLAMP: out = ct_d_clamp(va, ct_d_sanitize(nd->p0), ct_d_sanitize(nd->p1)); break;
        case CT_DOP_ABS: out = fabs(va); break;
        case CT_DOP_SQUEEZE: {
            double c = ct_d_clamp(va, -1.0, 1.0);
            out = c * 0.5 - c * c * c / 24.0;
            break;
        }
        case CT_DOP_SQUARE: out = va * va; break;
        case CT_DOP_CUBE: out = va * va * va; break;
        case CT_DOP_HALF_NEG: out = va > 0.0 ? va : va * 0.5; break;
        case CT_DOP_QUARTER_NEG: out = va > 0.0 ? va : va * 0.25; break;
        case CT_DOP_Y_GRAD: out = ct_d_eval_y_grad(nd, y); break;
        case CT_DOP_NOISE2D:
            if (nd->aux < cfg->noise_count)
                out = ct_d_normal2(&cfg->noises[nd->aux], (x + va) * nd->p0, (z + vb) * nd->p1);
            break;
        case CT_DOP_NOISE3D:
            if (nd->aux < cfg->noise_count)
                out = ct_d_normal3(&cfg->noises[nd->aux], (x + va) * nd->p0, (y + vb) * nd->p1, (z + vc) * nd->p2);
            break;
        case CT_DOP_SHIFT_A:
            if (nd->aux < cfg->noise_count)
                out = ct_d_normal3(&cfg->noises[nd->aux], x * 0.25, 0.0, z * 0.25) * 4.0;
            break;
        case CT_DOP_SHIFT_B:
            if (nd->aux < cfg->noise_count)
                out = ct_d_normal3(&cfg->noises[nd->aux], z * 0.25, x * 0.25, 0.0) * 4.0;
            break;
        case CT_DOP_SPLINE:
            if (nd->aux < cfg->spline_count)
                out = ct_d_eval_spline(&cfg->splines[nd->aux], va);
            break;
        case CT_DOP_INTERPOLATE:
            if (nd->b == CT_NO_NODE) out = va;
            else out = ct_d_safe_lerp(va, vb, (nd->c != CT_NO_NODE) ? vc : nd->p0);
            break;
        default: out = 0.0; break;
    }
    return ct_d_sanitize(out);
}

// Interval sign classification matching `CompiledDensityGraph.classify_slab_sign`.
__device__ uint8_t ct_d_classify_slab(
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
        if (nd->dep == 0) {
            lo[i] = nd->const_val;
            hi[i] = nd->const_val;
        } else if (nd->dep == 2) {
            lo[i] = xz_min[i];
            hi[i] = xz_max[i];
        } else {
            double alo = (nd->a != CT_NO_NODE && nd->a < i) ? lo[nd->a] : 0.0;
            double ahi = (nd->a != CT_NO_NODE && nd->a < i) ? hi[nd->a] : 0.0;
            double blo = (nd->b != CT_NO_NODE && nd->b < i) ? lo[nd->b] : 0.0;
            double bhi = (nd->b != CT_NO_NODE && nd->b < i) ? hi[nd->b] : 0.0;
            double rlo = -CT_DENSITY_LIMIT, rhi = CT_DENSITY_LIMIT;
            if (nd->op == CT_DOP_Y_GRAD) {
                double yv = ct_d_sanitize(ct_d_eval_y_grad(nd, wy));
                rlo = yv; rhi = yv;
            } else if (nd->op == CT_DOP_NOISE3D || nd->op == CT_DOP_NOISE2D) {
                double mv = (nd->aux < cfg->noise_count) ? cfg->noises[nd->aux].max_value : 0.0;
                rlo = -mv; rhi = mv;
            } else if (nd->op == CT_DOP_ADD) {
                if (fabs(alo) > CT_INTERVAL_SAFE_MAG || fabs(ahi) > CT_INTERVAL_SAFE_MAG
                    || fabs(blo) > CT_INTERVAL_SAFE_MAG || fabs(bhi) > CT_INTERVAL_SAFE_MAG) {
                    rlo = -CT_DENSITY_LIMIT; rhi = CT_DENSITY_LIMIT;
                } else {
                    rlo = ct_d_sanitize(alo + blo);
                    rhi = ct_d_sanitize(ahi + bhi);
                }
            } else if (nd->op == CT_DOP_MUL) {
                if (fabs(alo) > CT_INTERVAL_SAFE_MAG || fabs(ahi) > CT_INTERVAL_SAFE_MAG
                    || fabs(blo) > CT_INTERVAL_SAFE_MAG || fabs(bhi) > CT_INTERVAL_SAFE_MAG) {
                    rlo = -CT_DENSITY_LIMIT; rhi = CT_DENSITY_LIMIT;
                } else {
                    double p0 = alo * blo, p1 = alo * bhi, p2 = ahi * blo, p3 = ahi * bhi;
                    double mn = fmin(fmin(p0, p1), fmin(p2, p3));
                    double mx = fmax(fmax(p0, p1), fmax(p2, p3));
                    rlo = ct_d_sanitize(mn); rhi = ct_d_sanitize(mx);
                }
            } else if (nd->op == CT_DOP_MIN) {
                rlo = fmin(alo, blo); rhi = fmin(ahi, bhi);
            } else if (nd->op == CT_DOP_MAX) {
                rlo = fmax(alo, blo); rhi = fmax(ahi, bhi);
            } else if (nd->op == CT_DOP_CLAMP) {
                double clo = ct_d_sanitize(nd->p0), chi = ct_d_sanitize(nd->p1);
                rlo = ct_d_clamp(alo, clo, chi); rhi = ct_d_clamp(ahi, clo, chi);
            } else if (nd->op == CT_DOP_ABS) {
                if (alo >= 0.0) { rlo = alo; rhi = ahi; }
                else if (ahi <= 0.0) { rlo = -ahi; rhi = -alo; }
                else { rlo = 0.0; rhi = fmax(fabs(alo), fabs(ahi)); }
            } else if (nd->op == CT_DOP_SQUEEZE) {
                double c0 = ct_d_clamp(alo, -1.0, 1.0), c1 = ct_d_clamp(ahi, -1.0, 1.0);
                rlo = c0 * 0.5 - c0 * c0 * c0 / 24.0;
                rhi = c1 * 0.5 - c1 * c1 * c1 / 24.0;
            } else if (nd->op == CT_DOP_SQUARE) {
                if (alo >= 0.0) { rlo = ct_d_sanitize(alo * alo); rhi = ct_d_sanitize(ahi * ahi); }
                else if (ahi <= 0.0) { rlo = ct_d_sanitize(ahi * ahi); rhi = ct_d_sanitize(alo * alo); }
                else { rlo = 0.0; rhi = ct_d_sanitize(fmax(alo * alo, ahi * ahi)); }
            } else if (nd->op == CT_DOP_CUBE) {
                rlo = ct_d_sanitize(alo * alo * alo); rhi = ct_d_sanitize(ahi * ahi * ahi);
            } else if (nd->op == CT_DOP_HALF_NEG) {
                rlo = alo > 0.0 ? alo : alo * 0.5; rhi = ahi > 0.0 ? ahi : ahi * 0.5;
            } else if (nd->op == CT_DOP_QUARTER_NEG) {
                rlo = alo > 0.0 ? alo : alo * 0.25; rhi = ahi > 0.0 ? ahi : ahi * 0.25;
            } else if (nd->op == CT_DOP_SPLINE) {
                if (nd->aux < cfg->spline_count) {
                    rlo = cfg->splines[nd->aux].min_bound;
                    rhi = cfg->splines[nd->aux].max_bound;
                } else { rlo = 0.0; rhi = 0.0; }
            } else if (nd->op == CT_DOP_INTERPOLATE) {
                if (nd->b == CT_NO_NODE) { rlo = alo; rhi = ahi; }
                else { rlo = -CT_DENSITY_LIMIT; rhi = CT_DENSITY_LIMIT; }
            }
            lo[i] = rlo; hi[i] = rhi;
        }
    }
    uint32_t r = cfg->density_root;
    if (lo[r] > CT_INTERVAL_EPS) return CT_SLAB_ALL_POS;
    if (hi[r] < -CT_INTERVAL_EPS) return CT_SLAB_ALL_NEG;
    return CT_SLAB_MIXED;
}

// ============================================================================
// Climate, Bedrock Hash, and Surface Rules (exact integer arithmetic)
// ============================================================================

__device__ __forceinline__ int32_t ct_quantize_climate(double v) {
    if (!(v == v)) return 0;
    double c = ct_d_clamp(v, -200000.0, 200000.0);
    return (int32_t)(c * 10000.0);
}

__device__ __forceinline__ int64_t ct_span_dist(int32_t lo, int32_t hi, int32_t v) {
    int64_t v64 = (int64_t)v;
    if (v64 > (int64_t)hi) return v64 - (int64_t)hi;
    if (v64 < (int64_t)lo) return (int64_t)lo - v64;
    return 0LL;
}

__device__ __forceinline__ int64_t ct_sat_sq(int64_t d) {
    int64_t ad = d < 0 ? -d : d;
    if (ad >= 3037000499LL) return INT64_MAX;
    return ad * ad;
}

__device__ __forceinline__ int64_t ct_sat_add(int64_t a, int64_t b) {
    if (b > 0 && a > INT64_MAX - b) return INT64_MAX;
    return a + b;
}

__device__ uint16_t ct_find_biome(
    const CtGenConfigDesc* cfg,
    int32_t t, int32_t h, int32_t c, int32_t e, int32_t d, int32_t w
) {
    uint32_t n = cfg->biome_target_count;
    if (n == 0u) return cfg->default_biome;
    uint16_t best_id = cfg->biome_targets[0].biome_id;
    int64_t best_dist = INT64_MAX;
    for (uint32_t i = 0; i < n; ++i) {
        const CtBiomeTargetDesc* bt = &cfg->biome_targets[i];
        int64_t acc = ct_sat_sq(ct_span_dist(bt->temp_min, bt->temp_max, t));
        acc = ct_sat_add(acc, ct_sat_sq(ct_span_dist(bt->humid_min, bt->humid_max, h)));
        acc = ct_sat_add(acc, ct_sat_sq(ct_span_dist(bt->cont_min, bt->cont_max, c)));
        acc = ct_sat_add(acc, ct_sat_sq(ct_span_dist(bt->erosion_min, bt->erosion_max, e)));
        acc = ct_sat_add(acc, ct_sat_sq(ct_span_dist(bt->depth_min, bt->depth_max, d)));
        acc = ct_sat_add(acc, ct_sat_sq(ct_span_dist(bt->weird_min, bt->weird_max, w)));
        acc = ct_sat_add(acc, ct_sat_sq((int64_t)bt->offset));
        if (i == 0 || acc < best_dist) {
            best_dist = acc;
            best_id = bt->biome_id;
            if (acc == 0LL) return best_id;
        }
    }
    return best_id;
}

__device__ __forceinline__ uint64_t ct_mix_stafford_13(uint64_t z) {
    uint64_t a = (z ^ (z >> 30)) * CT_STAFFORD_MUL1;
    uint64_t b = (a ^ (a >> 27)) * CT_STAFFORD_MUL2;
    return b ^ (b >> 31);
}

__device__ __forceinline__ bool ct_bedrock_rolls(uint64_t seed, int64_t wx, int32_t wy, int64_t wz, uint64_t denom) {
    uint64_t ux = (uint64_t)wx;
    uint64_t uy = (uint64_t)(int64_t)wy;
    uint64_t uz = (uint64_t)wz;
    uint64_t h0 = ct_mix_stafford_13(ux + CT_SILVER_RATIO_64);
    uint64_t h1 = ct_mix_stafford_13((h0 ^ uy) + CT_GOLDEN_RATIO_64);
    uint64_t hp = ct_mix_stafford_13((h1 ^ uz) + CT_POS_SALT_Z);
    uint64_t h = ct_mix_stafford_13(seed ^ CT_SALT_BEDROCK ^ hp);
    return (h % denom) == 0ULL;
}

__device__ bool ct_eval_surface_rules(
    const CtGenConfigDesc* cfg,
    int32_t y, int32_t surface_y, int32_t depth_above, int32_t depth_below,
    uint16_t biome, int32_t water_y, double surf_noise,
    uint32_t* out_state
) {
    uint32_t n_rules = cfg->surface_rule_count;
    uint32_t n_roots = cfg->surface_root_count;
    int64_t y64 = (int64_t)y;
    for (uint32_t ri = 0; ri < n_roots; ++ri) {
        uint32_t cur = cfg->surface_roots[ri];
        uint32_t steps = 0;
        while (cur < n_rules && steps < n_rules) {
            steps++;
            const CtSurfaceRuleDesc* r = &cfg->surface_rules[cur];
            if (r->tag == CT_SR_STATE) {
                *out_state = r->u_param;
                return true;
            } else if (r->tag == CT_SR_ABOVE_Y) {
                int64_t base = (r->u_param == CT_YANCHOR_SURFACE) ? (int64_t)surface_y
                             : ((r->u_param == CT_YANCHOR_WATER) ? (int64_t)water_y : 0LL);
                if (y64 >= base + (int64_t)r->i_param) cur = r->then_rule;
                else break;
            } else if (r->tag == CT_SR_BELOW_Y) {
                int64_t base = (r->u_param == CT_YANCHOR_SURFACE) ? (int64_t)surface_y
                             : ((r->u_param == CT_YANCHOR_WATER) ? (int64_t)water_y : 0LL);
                if (y64 < base + (int64_t)r->i_param) cur = r->then_rule;
                else break;
            } else if (r->tag == CT_SR_BIOME_IS) {
                if (biome == (uint16_t)r->i_param) cur = r->then_rule;
                else break;
            } else if (r->tag == CT_SR_STONE_DEPTH) {
                int32_t d = (r->u_param != 0u) ? depth_below : depth_above;
                if (d >= 0 && d <= r->i_param) cur = r->then_rule;
                else break;
            } else if (r->tag == CT_SR_NOISE_THRESHOLD) {
                if (surf_noise >= r->min_noise && surf_noise <= r->max_noise) cur = r->then_rule;
                else break;
            } else {
                break;
            }
        }
    }
    return false;
}

// ============================================================================
// Fused Block-Per-Chunk Kernel: 256 threads = 16x16 columns!
// Runs Noise + Biomes + Surface + Carve completely in VRAM with coalesced I/O.
// ============================================================================
__global__ void k_chunk_gen_exact_f64(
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

    int32_t tid = threadIdx.x; // 0..255 => lz = tid >> 4, lx = tid & 15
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

    // Shared state for 25-corner slabs and block reductions.
    __shared__ double s_bot[25];
    __shared__ double s_top[25];
    __shared__ double s_xz_min[CT_MAX_DENSITY_NODES];
    __shared__ double s_xz_max[CT_MAX_DENSITY_NODES];
    __shared__ uint8_t s_bot_sign;
    __shared__ uint8_t s_top_sign;
    __shared__ uint8_t s_bot_evaled;
    __shared__ int32_t s_max_ne;
    __shared__ int32_t s_max_carv;
    __shared__ int32_t s_solid_floor_ry;
    __shared__ uint8_t s_floor_intact;

    // 25 corner threads keep their own local DEP_XZ scratch across all Y slabs!
    // (Only threads 0..24 touch this; threads 25..255 skip it completely.)
    double corner_xz_scratch[CT_MAX_DENSITY_NODES];
    double corner_wx = 0.0, corner_wz = 0.0;
    if (tid < 25) {
        int32_t gx = tid % 5;
        int32_t gz = tid / 5;
        corner_wx = (double)(wx0 + (int64_t)gx * 4LL);
        corner_wz = (double)(wz0 + (int64_t)gz * 4LL);
        for (uint32_t i = 0; i < cfg->node_count; ++i) {
            if (cfg->nodes[i].dep == 0) corner_xz_scratch[i] = cfg->nodes[i].const_val;
        }
        for (uint32_t oi = 0; oi < cfg->xz_op_count; ++oi) {
            uint32_t ni = cfg->xz_ops[oi];
            corner_xz_scratch[ni] = ct_d_eval_node_point(cfg, ni, corner_wx, 0.0, corner_wz, corner_xz_scratch);
        }
    }

    // Simultaneously, threads 32..47 compute all 16 biome columns!
    if (tid >= 32 && tid < 48) {
        int32_t btid = tid - 32;
        int32_t qx = btid & 3;
        int32_t qz = btid >> 2;
        double wx = (double)(wx0 + (int64_t)qx * 4LL + 2LL);
        double wz = (double)(wz0 + (int64_t)qz * 4LL + 2LL);
        double temp = ct_d_normal2(&cfg->cave_noise, (wx + 1137.0) * 0.12, (wz - 2741.0) * 0.12);
        double hum  = ct_d_normal2(&cfg->cave_noise, (wx - 3917.0) * 0.12, (wz + 1861.0) * 0.12);
        double cont = (cfg->noise_count > 0u)
            ? ct_d_normal2(&cfg->noises[0], wx, wz)
            : ct_d_normal2(&cfg->cave_noise, (wx + 503.0) * 0.08, (wz + 911.0) * 0.08);
        double ero  = ct_d_normal2(&cfg->cave_noise, (wx + 7129.0) * 0.09, (wz + 421.0) * 0.09);
        double wrd  = ct_d_normal2(&cfg->cave_noise, (wx - 823.0) * 0.15, (wz - 6311.0) * 0.15);
        int32_t qt = ct_quantize_climate(temp);
        int32_t qh = ct_quantize_climate(hum);
        int32_t qc = ct_quantize_climate(cont);
        int32_t qe = ct_quantize_climate(ero);
        int32_t qw = ct_quantize_climate(wrd);
        double h_f = (double)h;
        double min_y_f = (double)min_y;
        double sea_f = (double)sea_y;
        if (cfg->biomes_depth_invariant) {
            int32_t qd = ct_quantize_climate((sea_f - (min_y_f + 2.0)) / h_f);
            uint16_t bid = ct_find_biome(cfg, qt, qh, qc, qe, qd, qw);
            for (int32_t qy = 0; qy < layers; ++qy) {
                biomes[(qy * 4 + qz) * 4 + qx] = bid;
            }
        } else {
            for (int32_t qy = 0; qy < layers; ++qy) {
                double wy = min_y_f + (double)qy * 4.0 + 2.0;
                int32_t qd = ct_quantize_climate((sea_f - wy) / h_f);
                biomes[(qy * 4 + qz) * 4 + qx] = ct_find_biome(cfg, qt, qh, qc, qe, qd, qw);
            }
        }
    }

    // Reduce exact [min, max] across 25 corners for each DEP_XZ node using warp 0 shuffles!
    __syncthreads();
    for (uint32_t oi = 0; oi < cfg->xz_op_count; ++oi) {
        uint32_t ni = cfg->xz_ops[oi];
        if (tid < 25) s_bot[tid] = corner_xz_scratch[ni];
        __syncthreads();
        if (tid == 0) {
            double mn = s_bot[0], mx = s_bot[0];
            for (int k = 1; k < 25; ++k) {
                if (s_bot[k] < mn) mn = s_bot[k];
                if (s_bot[k] > mx) mx = s_bot[k];
            }
            s_xz_min[ni] = mn;
            s_xz_max[ni] = mx;
        }
        __syncthreads();
    }

    bool has_water = (cfg->water_state != cfg->air_state);
    bool has_deepslate = (cfg->deepslate_state != cfg->air_state);
    bool has_bedrock = (cfg->bedrock_state != cfg->air_state);

    // Phase B: Stage 1 NOISE (interval-culled 3D slabs + coalesced 256-thread voxel writes).
    if (tid == 0) {
        s_bot_sign = ct_d_classify_slab(cfg, (double)min_y, s_xz_min, s_xz_max);
        s_bot_evaled = (s_bot_sign == CT_SLAB_MIXED) ? 1u : 0u;
        s_max_ne = -1;
        s_max_carv = -1;
        s_solid_floor_ry = -1;
        s_floor_intact = 1u;
    }
    __syncthreads();

    if (s_bot_evaled && tid < 25) {
        double wy_b = (double)min_y;
        for (uint32_t yi = 0; yi < cfg->y_op_count; ++yi) {
            uint32_t ni = cfg->y_ops[yi];
            corner_xz_scratch[ni] = ct_d_eval_node_point(cfg, ni, corner_wx, wy_b, corner_wz, corner_xz_scratch);
        }
        for (uint32_t xi = 0; xi < cfg->xyz_op_count; ++xi) {
            uint32_t ni = cfg->xyz_ops[xi];
            corner_xz_scratch[ni] = ct_d_eval_node_point(cfg, ni, corner_wx, wy_b, corner_wz, corner_xz_scratch);
        }
        s_bot[tid] = corner_xz_scratch[cfg->density_root];
    }
    __syncthreads();

    int32_t col_max_ne = -1;
    int32_t col_max_carv = -1;

    int32_t gx = lx >> 2;
    int32_t gz = lz >> 2;
    double tx = (double)(lx & 3) * 0.25;
    double tz = (double)(lz & 3) * 0.25;
    int32_t c00 = gz * 5 + gx;
    int32_t c10 = c00 + 1;
    int32_t c01 = c00 + 5;
    int32_t c11 = c01 + 1;

    for (int32_t y0 = 0; y0 < h; y0 += 4) {
        double wy_top = (double)(min_y + y0 + 4);
        int32_t rows = (y0 + 4 <= h) ? 4 : (h - y0);

        if (tid == 0) {
            s_top_sign = ct_d_classify_slab(cfg, wy_top, s_xz_min, s_xz_max);
        }
        __syncthreads();

        uint8_t bsign = s_bot_sign;
        uint8_t tsign = s_top_sign;

        if (bsign == CT_SLAB_ALL_POS && tsign == CT_SLAB_ALL_POS) {
            if (tid == 0 && s_floor_intact && cfg->stone_state != cfg->air_state && cfg->stone_state != cfg->water_state) {
                s_solid_floor_ry = y0 + rows - 1;
            }
            for (int32_t cy = 0; cy < rows; ++cy) {
                int32_t ry = y0 + cy;
                int32_t wy = min_y + ry;
                uint32_t st = (wy < 0 && has_deepslate) ? cfg->deepslate_state : cfg->stone_state;
                voxels[ry * 256 + tid] = st;
                if (st != cfg->air_state) {
                    col_max_ne = ry;
                    if (st == cfg->stone_state || (has_deepslate && st == cfg->deepslate_state)) col_max_carv = ry;
                }
            }
            __syncthreads();
            if (tid == 0) { s_bot_sign = CT_SLAB_ALL_POS; s_bot_evaled = 0u; }
            __syncthreads();
        } else if (bsign == CT_SLAB_ALL_NEG && tsign == CT_SLAB_ALL_NEG) {
            if (tid == 0) s_floor_intact = 0u;
            for (int32_t cy = 0; cy < rows; ++cy) {
                int32_t ry = y0 + cy;
                int32_t wy = min_y + ry;
                uint32_t st = (has_water && wy < sea_y) ? cfg->water_state : cfg->air_state;
                voxels[ry * 256 + tid] = st;
                if (st != cfg->air_state) col_max_ne = ry;
            }
            __syncthreads();
            if (tid == 0) { s_bot_sign = CT_SLAB_ALL_NEG; s_bot_evaled = 0u; }
            __syncthreads();
        } else {
            if (tid == 0) s_floor_intact = 0u;
            if (!s_bot_evaled && tid < 25) {
                double wy_b = (double)(min_y + y0);
                for (uint32_t yi = 0; yi < cfg->y_op_count; ++yi) {
                    uint32_t ni = cfg->y_ops[yi];
                    corner_xz_scratch[ni] = ct_d_eval_node_point(cfg, ni, corner_wx, wy_b, corner_wz, corner_xz_scratch);
                }
                for (uint32_t xi = 0; xi < cfg->xyz_op_count; ++xi) {
                    uint32_t ni = cfg->xyz_ops[xi];
                    corner_xz_scratch[ni] = ct_d_eval_node_point(cfg, ni, corner_wx, wy_b, corner_wz, corner_xz_scratch);
                }
                s_bot[tid] = corner_xz_scratch[cfg->density_root];
            }
            if (tid < 25) {
                for (uint32_t yi = 0; yi < cfg->y_op_count; ++yi) {
                    uint32_t ni = cfg->y_ops[yi];
                    corner_xz_scratch[ni] = ct_d_eval_node_point(cfg, ni, corner_wx, wy_top, corner_wz, corner_xz_scratch);
                }
                for (uint32_t xi = 0; xi < cfg->xyz_op_count; ++xi) {
                    uint32_t ni = cfg->xyz_ops[xi];
                    corner_xz_scratch[ni] = ct_d_eval_node_point(cfg, ni, corner_wx, wy_top, corner_wz, corner_xz_scratch);
                }
                s_top[tid] = corner_xz_scratch[cfg->density_root];
            }
            __syncthreads();

            double b00 = s_bot[c00], b10 = s_bot[c10], b01 = s_bot[c01], b11 = s_bot[c11];
            double t00 = s_top[c00], t10 = s_top[c10], t01 = s_top[c01], t11 = s_top[c11];
            for (int32_t cy = 0; cy < rows; ++cy) {
                int32_t ry = y0 + cy;
                int32_t wy = min_y + ry;
                double ty = (double)cy * 0.25;
                double d00 = ct_d_lerp(b00, t00, ty);
                double d10 = ct_d_lerp(b10, t10, ty);
                double d01 = ct_d_lerp(b01, t01, ty);
                double d11 = ct_d_lerp(b11, t11, ty);
                double dx0 = ct_d_lerp(d00, d01, tz);
                double dx1 = ct_d_lerp(d10, d11, tz);
                double d = ct_d_lerp(dx0, dx1, tx);
                uint32_t solid_state = (wy < 0 && has_deepslate) ? cfg->deepslate_state : cfg->stone_state;
                uint32_t open_state = (has_water && wy < sea_y) ? cfg->water_state : cfg->air_state;
                uint32_t st = (d > 0.0) ? solid_state : open_state;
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

    // Reduce block-wide max_ne across 256 threads.
    atomicMax(&s_max_ne, col_max_ne);
    __syncthreads();

    // ========================================================================
    // Phase C: Stage 2 SURFACE (all 256 columns in parallel, coalesced!)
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
                if (st == cfg->air_state || st == cfg->water_state) {
                    depth_below_buf[yu] = 0;
                    d_up = 0;
                } else {
                    depth_below_buf[yu] = (int16_t)(d_up > 32767 ? 32767 : d_up);
                    d_up++;
                }
            }
        }

        double surf_noise = (has_rules && cfg->needs_surface_noise)
            ? ct_d_normal2(&cfg->cave_noise, (double)wx * 0.5, (double)wz * 0.5)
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
            if (has_bedrock && y_off == 0) {
                voxels[idx] = cfg->bedrock_state;
                if (0 > col_max_ne) col_max_ne = 0;
                d_down++;
                continue;
            }
            if (has_bedrock && y_off < 4 && ct_bedrock_rolls(seed, wx, wy, wz, (uint64_t)(y_off + 1))) {
                voxels[idx] = cfg->bedrock_state;
                if (y_off > col_max_ne) col_max_ne = y_off;
                d_down++;
                continue;
            }
            uint32_t cur = voxels[idx];
            if (cur == cfg->air_state || cur == cfg->water_state) {
                d_down = 0;
                continue;
            }
            if (!saw_surface) {
                surface_y = wy;
                saw_surface = true;
            }
            uint32_t final_st = cur;
            if (has_rules && (!cfg->has_depth_cap || d_down <= cfg->max_depth_above)) {
                int32_t qy = y_off >> 2;
                if (qy >= layers) qy = layers - 1;
                uint16_t bid = biomes[(qy * 4 + (lz >> 2)) * 4 + (lx >> 2)];
                int32_t db = (cfg->needs_depth_below && y_off < below_cap) ? (int32_t)depth_below_buf[y_off] : 0;
                uint32_t repl = 0u;
                if (ct_eval_surface_rules(cfg, wy, surface_y, d_down, db, bid, sea_y, surf_noise, &repl)) {
                    voxels[idx] = repl;
                    final_st = repl;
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

    if (tid == 0) { s_max_carv = -1; }
    __syncthreads();
    atomicMax(&s_max_carv, col_max_carv);
    atomicMax(&s_max_ne, col_max_ne);
    __syncthreads();

    // ========================================================================
    // Phase D: Stage 3 CARVE (height-culled 25-corner parallel cave slabs!)
    // ========================================================================
    int32_t carve_limit = (s_max_carv >= 0) ? ((s_max_carv + 1 < h) ? (s_max_carv + 1) : h) : 0;
    if (carve_limit > 0 && cfg->cave_noise.value_factor != 0.0) {
        if (tid < 25) {
            s_bot[tid] = ct_d_normal3(&cfg->cave_noise, corner_wx, (double)min_y * 1.35, corner_wz);
        }
        __syncthreads();

        double thresh = cfg->cave_thresh;
        double thresh_guard = thresh - CT_SIGN_EPS;
        for (int32_t y0 = 0; y0 < carve_limit; y0 += 4) {
            if (tid < 25) {
                s_top[tid] = ct_d_normal3(&cfg->cave_noise, corner_wx, (double)(min_y + y0 + 4) * 1.35, corner_wz);
            }
            __syncthreads();

            double b00 = s_bot[c00], b10 = s_bot[c10], b01 = s_bot[c01], b11 = s_bot[c11];
            double t00 = s_top[c00], t10 = s_top[c10], t01 = s_top[c01], t11 = s_top[c11];
            double mx = fmax(fmax(fmax(b00, b10), fmax(b01, b11)), fmax(fmax(t00, t10), fmax(t01, t11)));
            // Two-phase race-free carving: Phase 1 reads voxels & fluid neighbors into a 4-bit mask;
            // __syncthreads() ensures all reads finish before Phase 2 writes air_state.
            uint8_t carve_mask = 0u;
            int32_t rows = (y0 + 4 <= h) ? 4 : (h - y0);
            if (mx >= thresh_guard) {
                for (int32_t cy = 0; cy < rows; ++cy) {
                    int32_t ry = y0 + cy;
                    if (has_bedrock && ry == 0) continue;
                    double ty = (double)cy * 0.25;
                    double d00 = ct_d_lerp(b00, t00, ty);
                    double d10 = ct_d_lerp(b10, t10, ty);
                    double d01 = ct_d_lerp(b01, t01, ty);
                    double d11 = ct_d_lerp(b11, t11, ty);
                    double dx0 = ct_d_lerp(d00, d01, tz);
                    double dx1 = ct_d_lerp(d10, d11, tz);
                    double v = ct_d_lerp(dx0, dx1, tx);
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
                            if (!fluid) {
                                carve_mask |= (uint8_t)(1u << cy);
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
            if (tid < 25) s_bot[tid] = s_top[tid];
            __syncthreads();
        }
    }

    if (tid == 0) {
        all_max_ne[chunk_idx] = s_max_ne;
    }
}

extern "C" void ct_launch_exact_f64(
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
    k_chunk_gen_exact_f64<<<count, 256, 0, stream>>>(
        d_cfg, seed, d_coords_xz, count, d_voxels, d_biomes, d_max_ne
    );
}
