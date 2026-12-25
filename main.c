#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <string.h>

#include "src/type_aliases.h"
#include "src/vec.h"
#include "src/ray.h"
#include "src/camera.h"
#include "src/bvh.h"
#include "src/caustics.h"
#include "src/scene.h"
#include "src/renderer.h"
#include "src/image_utils.h"
#include "history/main1.h"
#include "history/main2.h"
#include "history/main3.h"
#include "history/main4.h"
#include "history/main5.h"

static bool readl(long *res, const char *str)
{
    errno = 0;
    char *endptr;
    long val = strtol(str, &endptr, 10);
    if (errno || *endptr || endptr == str)
        return false;
    *res = val;
    return true;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOFBF, 1000);
    
    if (argc == 2 && !strcmp(argv[1], "history")) {
        main1(), main2();
        char *params[] = { argv[0], NULL };
        main3(1, params);
        main4(1, params);
        main5(1, params);
        return 0;
    }
    long width, height, spp;
    if (
        argc < 6
        || !readl(&width, argv[3])
        || !readl(&height, argv[4])
        || !readl(&spp, argv[5])
    ) {
        fprintf(
            stderr,
            "Usage:\n -- 1.%s <scene_file> [output.png] <width> <height> <spp>\n -- 2. %s history\n",
            argv[0], argv[0]
        );
        return 1;
    }

    Scene sc = scene_default();
    if (!scene_load_config(&sc, argv[1])) {
        fprintf(stderr, "Failed to load config: %s\n", argv[1]);
        scene_free(&sc);
        return 1;
    }
    scene_update_cam(&sc, width, height);
    sc.spp = spp;

    const char *out_path = argc >= 3 ? argv[2] : "output/output.png";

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
            fb[idx] = acc.r;
            fb[idx + 1] = acc.g;
            fb[idx + 2] = acc.b;
        }

        total_aabb_tests += row_stats.aabb_tests;
        total_tri_tests += row_stats.tri_tests;
    }

    double dt = omp_get_wtime() - t0;
    double px_count = sc.width * sc.height;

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
