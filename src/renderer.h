#ifndef RENDERER_H
#define RENDERER_H

#include "type_aliases.h"

struct scene;
struct ray;

struct vec3 trace_ray(const struct scene *sc, struct ray r, int depth, u32 *rng);

#endif
