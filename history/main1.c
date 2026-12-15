#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include "../src/vec.h"
#include "../src/image_utils.h"

int main1()
{
    constexpr int width  = 800;
    constexpr int height = 600;

    float *fb = calloc((size_t)width * height * 3, sizeof(float));
    if (!fb) {
        fprintf(stderr, "Failed to allocate framebuffer\n");
        return 1;
    }

    double t0 = omp_get_wtime();

    #pragma omp parallel for schedule(dynamic, 1)
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            // y = 0 в image_utils.c соответствует низу картинки
            float u = (x + .5f) / width;
            float v = (y + .5f) / height;

            Vec3 col = v3(u, v, .25f);

            size_t idx = ((size_t)y * width + x) * 3;
            fb[idx + 0] = col.r;
            fb[idx + 1] = col.g;
            fb[idx + 2] = col.b;
        }
    }

    double dt = omp_get_wtime() - t0;
    printf("Rendered in %.3f ms (threads: %d)\n", dt * 1000., omp_get_max_threads());

    if (!save_image_f32_png_rgb(fb, "output/step1_grad.png", width, height, 3, 2.2f)) {
        fprintf(stderr, "Failed to write output.png\n");
        free(fb);
        return 1;
    }

    free(fb);
    return 0;
}
