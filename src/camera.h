#ifndef CAMERA_H
#define CAMERA_H

#include "macros.h"
#include "vec.h"

struct ray;

typedef enum {
    SAMPLE_REGULAR,
    SAMPLE_RANDOM,
    SAMPLE_HAMMERSLEY
} SampleMode;

typedef struct camera {
    Vec3 origin, lower_left;
    Vec3 horizontal, vertical;
    Vec3 u, v, w;
} Camera;

Camera camera(Vec3 lookfrom, Vec3 lookat, Vec3 vup, f32 vfov_deg, f32 aspect);
struct ray camera_get_ray(
    const Camera *cam, s32 px, s32 py, s32 width, s32 height,
    s32 sample_idx, s32 spp, SampleMode mode, u32 *rng_state
);

static inline u32 rng_next(u32 *state)
{
    u32 x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *state = x;
}

static inline ALWAYS_INLINE f32 rng_f32(u32 *state)
{
    return (rng_next(state) >> 8) * (1.f / 16777216.f);
}

#endif
