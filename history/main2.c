#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <float.h>
#include <math.h>
#include <omp.h>

#include "../src/vec.h"
#include "../src/ray.h"
#include "../src/camera.h"
#include "../src/primitives.h"
#include "../src/image_utils.h"

typedef struct test_scene {
    Sphere spheres[4];
    int sphere_count;
    Quad quads[4];
    int quad_count;
    Triangle tris[4];
    int tri_count;
    Box boxes[4];
    int box_count;
} TestScene;

static bool scene_hit(const TestScene *sc, Ray r, float t_min, float t_max, HitRecord *rec)
{
    HitRecord temp;
    bool hit_anything = false;
    float closest = t_max;

    for (int i = 0; i < sc->sphere_count; i++) {
        if (hit_sphere(&sc->spheres[i], r, t_min, closest, &temp)) {
            hit_anything = true;
            closest = temp.t;
            *rec = temp;
        }
    }
    for (int i = 0; i < sc->quad_count; i++) {
        if (hit_quad(&sc->quads[i], r, t_min, closest, &temp)) {
            hit_anything = true;
            closest = temp.t;
            *rec = temp;
        }
    }
    for (int i = 0; i < sc->tri_count; i++) {
        if (hit_triangle(&sc->tris[i], r, t_min, closest, &temp)) {
            hit_anything = true;
            closest = temp.t;
            *rec = temp;
        }
    }
    for (int i = 0; i < sc->box_count; i++) {
        if (hit_box(&sc->boxes[i], r, t_min, closest, &temp)) {
            hit_anything = true;
            closest = temp.t;
            *rec = temp;
        }
    }
    return hit_anything;
}

static Vec3 trace_debug(const TestScene *sc, Ray r)
{
    HitRecord rec;
    if (scene_hit(sc, r, 1e-4f, FLT_MAX, &rec)) {
        Vec3 n_col = v3_scale(v3_add(rec.shading_normal, v3(1.f, 1.f, 1.f)), .5f);

        int cx = floorf(rec.u * 8.f);
        int cy = floorf(rec.v * 8.f);
        float checker = ((cx + cy) & 1) ? 1.f : .65f;
        return v3_scale(n_col, checker);
    }

    // Sky gradient
    float t = .5f * (r.dir.y + 1.f);
    return v3_add(
        v3_scale(v3(1.f, 1.f, 1.f), 1.f - t),
        v3_scale(v3(.45f, .68f, 1.f), t)
    );
}

int main2()
{
    constexpr int width = 800;
    constexpr int height = 600;
    constexpr int spp = 16;

    TestScene sc = {0};

    // 1. Floor rectangle: [-4, 4] in X and Z at y = 0
    sc.quads[sc.quad_count++] = quad(
        v3(-4.f, 0.f, -4.f),
        v3(8.f, 0.f, 0.f),
        v3(0.f, 0.f, 8.f),
        false,
        0
    );

    // 2. Sphere on the left
    sc.spheres[sc.sphere_count++] = (Sphere){
        .center = v3(-1.3f, .7f, -.3f),
        .radius = .7f,
        .mat_id = 1
    };

    // 3. Axis-aligned box on the right
    sc.boxes[sc.box_count++] = (Box){
        .min = v3(.5f, 0.f, -.8f),
        .max = v3(1.7f, 1.4f, .4f),
        .mat_id = 2
    };

    // 4. Triangle in the center-back
    sc.tris[sc.tri_count++] = (Triangle){
        .v0 = v3(-.6f, 0.f, -1.6f),
        .v1 = v3(.6f, 0.f, -1.6f),
        .v2 = v3(0.f, 1.6f, -1.2f),
        .uv0 = { 0.f, 0.f },
        .uv1 = { 1.f, 0.f },
        .uv2 = { .5f, 1.f },
        .has_vertex_normals = false,
        .mat_id = 3
    };

    Camera cam = camera(
        v3(0.f, 2.2f, 4.2f),
        v3(0.f, .7f, -.5f),
        v3(0.f, 1.f, 0.f),
        45.f,
        (float)width / height
    );

    float *fb = calloc((size_t)width * height * 3, sizeof(float));
    if (!fb) {
        fprintf(stderr, "Failed to allocate framebuffer\n");
        return 1;
    }

    double t0 = omp_get_wtime();

    #pragma omp parallel for schedule(dynamic, 1)
    for (int y = 0; y < height; y++) {
        // Unique per-row PRNG seed (never 0 for xorshift32)
        u32 rng = (u32)(y * 9781 + 1) | 1u;

        for (int x = 0; x < width; x++) {
            Vec3 acc = v3(0.f, 0.f, 0.f);

            for (int s = 0; s < spp; s++) {
                Ray r = camera_get_ray(&cam, x, y, width, height, s, spp, SAMPLE_HAMMERSLEY, &rng);
                acc = v3_add(acc, trace_debug(&sc, r));
            }

            acc = v3_scale(acc, 1.f / spp);

            size_t idx = ((size_t)y * width + x) * 3;
            fb[idx + 0] = acc.r;
            fb[idx + 1] = acc.g;
            fb[idx + 2] = acc.b;
        }
    }

    double dt = omp_get_wtime() - t0;
    printf("Rendered %dx%d @ %d spp in %.3f ms\n", width, height, spp, dt * 1000.);

    if (!save_image_f32_png_rgb(fb, "output/step2_test.png", width, height, 3, 2.2f)) {
        fprintf(stderr, "Failed to save step2_test.png\n");
        free(fb);
        return 1;
    }

    free(fb);
    return 0;
}
