#ifndef CAUSTICS_H
#define CAUSTICS_H

#include "type_aliases.h"

struct vec3;
struct scene;

typedef struct caustic_map {
    s32 width, height;
    s32 target_quad_idx;
    f32 *data; // RGB-буфер [height * width * 3]
    f64 gen_time_sec; // Время генерации для отчёта на защите
} CausticMap;

void caustics_init(CausticMap *cm, s32 width, s32 height, s32 target_quad_idx);
void caustics_free(CausticMap *cm);

void caustics_build(CausticMap *cm, const struct scene *sc, u32 photon_count, s32 blur_radius);

struct vec3 caustics_sample(const CausticMap *cm, f32 u, f32 v);

#endif
