#ifndef CAUSTICS_H
#define CAUSTICS_H

#include "type_aliases.h"

struct vec3;
struct scene;

typedef struct caustic_map {
    int width, height;
    int target_quad_idx;
    float *data; // RGB-буфер [height * width * 3]
    double gen_time_sec; // Время генерации для отчёта на защите
} CausticMap;

void caustics_init(CausticMap *cm, int width, int height, int target_quad_idx);
void caustics_free(CausticMap *cm);

void caustics_build(CausticMap *cm, const struct scene *sc, u32 photon_count, int blur_radius);

struct vec3 caustics_sample(const CausticMap *cm, float u, float v);

#endif
