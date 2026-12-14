#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#include "../src/vec.h"
#include "../src/ray.h"
#include "../src/camera.h"
#include "../src/primitives.h"
#include "../src/scene.h"
#include "../src/renderer.h"
#include "../src/image_utils.h"

static void build_default_scene(Scene *sc)
{
    scene_init(sc);
    sc->width = 800;
    sc->height = 600;
    sc->spp = 32;
    sc->max_depth = 8;

    sc->camera = camera_create(
        v3(0.f, 1.8f, 4.5f),
        v3(0.f, .65f, -.3f),
        v3(0.f, 1.f, 0.f),
        42.f,
        (float)sc->width / sc->height
    );

    int mat_floor = scene_add_material(sc, (Material){
        .type = MAT_DIFFUSE,
        .albedo = v3(.75f, .78f, .80f), .ks = .15f, .shininess = 16.f
    });
    int mat_red = scene_add_material(sc, (Material){
        .type = MAT_DIFFUSE,
        .albedo = v3(.85f, .22f, .20f), .ks = .35f, .shininess = 48.f
    });
    int mat_gold = scene_add_material(sc, (Material){
        .type = MAT_METAL,
        .albedo = v3(.95f, .78f, .35f), .fuzz = .08f
    });
    int mat_glass = scene_add_material(sc, (Material){
        .type = MAT_DIELECTRIC,
        .albedo = v3(.98f, .99f, 1.f), .ior = 1.5f
    });

    // Floor
    scene_add_quad(
        sc,
        quad(
            v3(-5.f, 0.f, -5.f),
            v3(10.f, 0.f, 0.f), v3(0.f, 0.f, 10.f),
            false, mat_floor
        )
    );

    // Diffuse red box in back-left
    scene_add_box(
        sc,
        (Box){ .min = v3(-1.8f, 0.f, -1.6f), .max = v3(-.6f, 1.2f, -.4f), .mat_id = mat_red }
    );

    // Glossy gold metal sphere on the right
    scene_add_sphere(
        sc,
        (Sphere){ .center = v3(1.15f, .7f, -.5f), .radius = .7f, .mat_id = mat_gold }
    );

    // Dielectric glass sphere in front-center
    scene_add_sphere(
        sc,
        (Sphere){ .center = v3(-.15f, .65f, .65f), .radius = .65f, .mat_id = mat_glass }
    );

    // Point light (soft shadows) + Directional key light
    scene_add_light(
        sc,
        (Light){
            .type = LIGHT_POINT, .pos_or_dir = v3(-2.5f, 4.f, 2.5f),
            .color = v3(1.f, .96f, .90f), .intensity = 18.f, .radius = .25f 
        }
    );
    scene_add_light(
        sc,
        (Light){
            .type = LIGHT_DIRECTIONAL, .pos_or_dir = v3(.6f, 1.f, .4f),
            .color = v3(.75f, .85f, 1.f), .intensity = 1.2f
        }
    );
}

int main3(int argc, char **argv)
{
    Scene sc;
    if (argc >= 2) {
        scene_init(&sc);
        if (!scene_load_config(&sc, argv[1])) {
            fprintf(stderr, "Failed to load config: %s\n", argv[1]);
            return 1;
        }
    } else {
        build_default_scene(&sc);
    }

    const char *out_path = (argc >= 3) ? argv[2] : "step3_materials.png";

    float *fb = calloc((size_t)sc.width * sc.height * 3, sizeof(float));
    if (!fb) {
        fprintf(stderr, "Out of memory\n");
        scene_free(&sc);
        return 1;
    }

    double t0 = omp_get_wtime();

    #pragma omp parallel for schedule(dynamic, 1)
    for (int y = 0; y < sc.height; ++y) {
        u32 rng = (u32)(y * 9781 + 17) | 1u;
        for (int x = 0; x < sc.width; ++x) {
            Vec3 acc = v3(0.f, 0.f, 0.f);
            RayStats _;
            for (int s = 0; s < sc.spp; s++) {
                Ray r = camera_get_ray(&sc.camera, x, y, sc.width, sc.height, s, sc.spp, sc.sample_mode, &rng);
                acc = v3_add(acc, trace_ray(&sc, r, sc.max_depth, &rng, &_));
            }
            acc = v3_scale(acc, 1.f / sc.spp);

            size_t idx = ((size_t)y * sc.width + x) * 3;
            fb[idx + 0] = acc.r;
            fb[idx + 1] = acc.g;
            fb[idx + 2] = acc.b;
        }
    }

    double dt = omp_get_wtime() - t0;
    printf("Rendered %dx%d @ %d spp in %.3f s\n", sc.width, sc.height, sc.spp, dt);

    if (!save_image_f32_png_rgb(fb, out_path, sc.width, sc.height, 3, 2.2f))
        fprintf(stderr, "Failed to save %s\n", out_path);

    free(fb);
    scene_free(&sc);
    return 0;
}
