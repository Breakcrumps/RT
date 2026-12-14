#ifndef RENDERER_H
#define RENDERER_H

#include "type_aliases.h"

struct scene;
struct ray;
struct ray_stats;

struct vec3 trace_ray(const struct scene *sc, struct ray r, int depth, u32 *rng, struct ray_stats *stats);

#endif
