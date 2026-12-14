#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#include "../src/type_aliases.h"
#include "../src/vec.h"
#include "../src/ray.h"
#include "../src/camera.h"
#include "../src/primitives.h"
#include "../src/bvh.h"
#include "../src/caustics.h"
#include "../src/obj_loader.h"
#include "../src/scene.h"
#include "../src/renderer.h"
#include "../src/image_utils.h"

static void build_default_scene(Scene *sc)
{
    scene_init(sc);
    scene_fill_defaults(sc);

    sc->camera = camera(
        v3(0.f, 1.8f, 4.2f),
        v3(0.f, .65f, -.2f),
        v3(0.f, 1.f, 0.f),
        42.f,
        (float)sc->width / sc->height
    );

    int mat_floor = scene_add_material(sc, (Material){
        .type = MAT_DIFFUSE,
        .albedo = v3(.35f, .38f, .42f), .ks = .15f, .shininess = 16.f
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
        .albedo = v3(.96f, .99f, 1.f), .ior = 1.5f
    });

    // Floor (quad_idx = 0)
    scene_add_quad(
        sc,
        quad(
            v3(-5.f, 0.f, -5.f),
            v3(10.f, 0.f, 0.f), v3(0.f, 0.f, 10.f),
            false, mat_floor
        )
    );

    // Background primitives to demonstrate refraction through the glass mesh
    scene_add_box(
        sc,
        (Box){ .min = v3(-1.7f, 0.f, -1.8f), .max = v3(-.6f, 1.1f, -.7f), .mat_id = mat_red }
    );
    scene_add_sphere(
        sc,
        (Sphere){ .center = v3(1.2f, .65f, -1.1f), .radius = .65f, .mat_id = mat_gold }
    );
    scene_add_sphere(
        sc,
        (Sphere){ .center = v3(0.f, .65f, 1.f), .radius = .65f, .mat_id = mat_glass }
    );

    // Glass OBJ mesh in center
    if (scene_load_obj_mesh(
        sc, "model.obj", v3(1.f, 0.f, .5f),
        1.4f, mat_glass, true
    ))
    {
        sc->mesh_mat_id = mat_glass;
        bvh_build(&sc->mesh_bvh, sc->mesh_tris, sc->mesh_tri_count);
    }

    // Lights
    scene_add_light(
        sc,
        (Light){
            .type = LIGHT_POINT, .pos_or_dir = v3(0.f, 5.f, 1.5f),
            .color = v3(1.f, .96f, .90f), .intensity = 14.f, .radius = .25f
        }
    );
    scene_add_light(
        sc,
        (Light){
            .type = LIGHT_DIRECTIONAL, .pos_or_dir = v3(.6f, 1.f, .4f),
            .color = v3(.75f, .85f, 1.f), .intensity = 1.1f
        }
    );

    caustics_init(&sc->caustics, 512, 512, 0);
    caustics_build(&sc->caustics, sc, 800000, 3);
}

int main5(int argc, char **argv)
{
    Scene sc;
    if (argc >= 2) {
        scene_init(&sc);
        scene_fill_defaults(&sc);
        if (!scene_load_config(&sc, argv[1])) {
            fprintf(stderr, "Failed to load config: %s\n", argv[1]);
            return 1;
        }
    } else {
        build_default_scene(&sc);
    }

    const char *out_path = argc >= 3 ? argv[2] : "output/step5_caustics.png";

    float *fb = calloc((size_t)sc.width * sc.height * 3, sizeof(float));
    if (!fb) {
        fprintf(stderr, "Out of memory\n");
        scene_free(&sc);
        return 1;
    }

    u64 total_aabb_tests = 0;
    u64 total_tri_tests = 0;

    double t0 = omp_get_wtime();

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:total_aabb_tests, total_tri_tests)
    for (int y = 0; y < sc.height; y++) {
        u32 rng = (u32)(y * 9781 + 17) | 1u;
        RayStats row_stats = {0};

        for (int x = 0; x < sc.width; x++) {
            Vec3 acc = v3(0.f, 0.f, 0.f);
            for (int s = 0; s < sc.spp; s++) {
                Ray r = camera_get_ray(
                    &sc.camera, x, y, sc.width, sc.height,
                    s, sc.spp, sc.sample_mode, &rng
                );
                acc = v3_add(acc, trace_ray(&sc, r, sc.max_depth, &rng, &row_stats));
            }
            acc = v3_scale(acc, 1.f / sc.spp);

            size_t idx = ((size_t)y * sc.width + x) * 3;
            fb[idx + 0] = acc.r;
            fb[idx + 1] = acc.g;
            fb[idx + 2] = acc.b;
        }

        total_aabb_tests += row_stats.aabb_tests;
        total_tri_tests += row_stats.tri_tests;
    }

    double dt = omp_get_wtime() - t0;
    double px_count = (double)sc.width * sc.height;

    printf("Rendered %dx%d @ %d spp in %.3f s\n", sc.width, sc.height, sc.spp, dt);
    printf(
        "BVH (%u tris, %u nodes): built in %.1f us | Avg/px: %.2f AABB tests, %.2f tri tests\n",
        sc.mesh_bvh.tri_count,
        sc.mesh_bvh.node_count,
        sc.mesh_bvh.build_time_sec * 1e6,
        total_aabb_tests / px_count,
        total_tri_tests / px_count
    );
    if (sc.caustics.data) {
        printf(
            "Caustics (%dx%d): built in %.3f ms\n",
            sc.caustics.width, sc.caustics.height,
            sc.caustics.gen_time_sec * 1e3
        );
    }

    if (!save_image_f32_png_rgb(fb, out_path, sc.width, sc.height, 3, 2.2f))
        fprintf(stderr, "Failed to save %s\n", out_path);

    free(fb);
    scene_free(&sc);
    return 0;
}
