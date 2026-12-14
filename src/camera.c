#define _USE_MATH_DEFINES
#include "camera.h"
#include "ray.h"
#include <math.h>

static inline float radical_inverse_vdc(u32 bits)
{
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return bits * 2.3283064365386963e-10f;
}

Camera camera_create(Vec3 lookfrom, Vec3 lookat, Vec3 vup, float vfov_deg, float aspect)
{
    float theta = vfov_deg * ((float)M_PI / 180.f);
    float half_h = tanf(theta * .5f);
    float half_w = aspect * half_h;

    Camera cam;
    cam.origin = lookfrom;
    cam.w = v3_norm(v3_sub(lookfrom, lookat));
    cam.u = v3_norm(v3_cross(vup, cam.w));
    cam.v = v3_cross(cam.w, cam.u);

    cam.horizontal = v3_scale(cam.u, 2.f * half_w);
    cam.vertical = v3_scale(cam.v, 2.f * half_h);
    cam.lower_left = v3_sub(
        v3_sub(
            v3_sub(cam.origin, v3_scale(cam.horizontal, .5f)),
            v3_scale(cam.vertical, .5f)
        ),
        cam.w
    );
    return cam;
}

Ray camera_get_ray(
    const Camera *cam, int px, int py, int width, int height,
    int sample_idx, int spp, SampleMode mode, u32 *rng_state
)
{
    float dx = .5f, dy = .5f;

    if (spp > 1) {
        if (mode == SAMPLE_RANDOM) {
            dx = rng_float(rng_state);
            dy = rng_float(rng_state);
        } else if (mode == SAMPLE_REGULAR) {
            int grid = sqrtf(spp);
            if (grid < 1)
                grid = 1;
            int gx = sample_idx % grid;
            int gy = (sample_idx / grid) % grid;
            dx = (gx + .5f) / grid;
            dy = (gy + .5f) / grid;
        } else if (mode == SAMPLE_HAMMERSLEY) {
            float jx = rng_float(rng_state);
            float jy = rng_float(rng_state);
            dx = fmodf((float)sample_idx / spp + jx, 1.f);
            dy = fmodf(radical_inverse_vdc(sample_idx) + jy, 1.f);
        }
    }

    float s = (px + dx) / width;
    float t = (py + dy) / height;

    Vec3 target = v3_add(
        cam->lower_left,
        v3_add(v3_scale(cam->horizontal, s), v3_scale(cam->vertical, t))
    );
    return ray(cam->origin, v3_norm(v3_sub(target, cam->origin)));
}
