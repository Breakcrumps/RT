#ifndef VEC_H
#define VEC_H

#include <math.h>
#include "macros.h"

typedef struct vec2 {
    float x, y;
} Vec2;

typedef struct vec3 {
    union {
        struct { float x, y, z; };
        struct { float r, g, b; };
        float v[3];
    };
} Vec3;

static inline ALWAYS_INLINE Vec3 v3(float x, float y, float z)
{
    return (Vec3){ x, y, z };
}

static inline ALWAYS_INLINE Vec3 v3_add(Vec3 a, Vec3 b)
{
    return v3(a.x + b.x, a.y + b.y, a.z + b.z);
}

static inline ALWAYS_INLINE Vec3 v3_sub(Vec3 a, Vec3 b)
{
    return v3(a.x - b.x, a.y - b.y, a.z - b.z);
}

static inline ALWAYS_INLINE Vec3 v3_mul(Vec3 a, Vec3 b)
{
    return v3(a.x * b.x, a.y * b.y, a.z * b.z);
}

static inline ALWAYS_INLINE Vec3 v3_scale(Vec3 a, float s)
{
    return v3(a.x * s, a.y * s, a.z * s);
}

static inline ALWAYS_INLINE Vec3 v3_neg(Vec3 a)
{
    return v3(-a.x, -a.y, -a.z);
}

static inline ALWAYS_INLINE float v3_dot(Vec3 a, Vec3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline ALWAYS_INLINE Vec3 v3_cross(Vec3 a, Vec3 b)
{
    return v3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

static inline ALWAYS_INLINE float v3_len_sq(Vec3 a)
{
    return v3_dot(a, a);
}

static inline float v3_len(Vec3 a)
{
    return sqrtf(v3_len_sq(a));
}

static inline Vec3 v3_norm(Vec3 a)
{
    float len = v3_len(a);
    return len > 0.f ? v3_scale(a, 1.f / len) : v3(0.f, 0.f, 0.f);
}

static inline ALWAYS_INLINE Vec3 v3_min(Vec3 a, Vec3 b)
{
    return v3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z));
}

static inline ALWAYS_INLINE Vec3 v3_max(Vec3 a, Vec3 b)
{
    return v3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z));
}

static inline ALWAYS_INLINE Vec3 v3_reflect(Vec3 v, Vec3 n)
{
    return v3_sub(v, v3_scale(n, 2.f * v3_dot(v, n)));
}

static inline Vec3 v3_refract(Vec3 uv, Vec3 n, float eta)
{
    float cos_theta = fminf(v3_dot(v3_neg(uv), n), 1.f);
    Vec3 r_perp = v3_scale(v3_add(uv, v3_scale(n, cos_theta)), eta);
    Vec3 r_par  = v3_scale(n, -sqrtf(fabsf(1.f - v3_len_sq(r_perp))));
    return v3_add(r_perp, r_par);
}

#endif