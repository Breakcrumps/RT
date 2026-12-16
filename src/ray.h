#ifndef RAY_H
#define RAY_H

#include "macros.h"
#include "vec.h"

typedef struct ray {
    Vec3 origin, dir, inv_dir;
} Ray;

typedef struct hit_record {
    Vec3 p, shading_normal, geom_normal;
    float t, u, v;
    int mat_id;
    bool front_face, is_caustic_receiver;
} HitRecord;

static inline ALWAYS_INLINE Ray ray(Vec3 origin, Vec3 dir)
{
    return (Ray){
        .origin = origin,
        .dir = dir,
        .inv_dir = v3(1.f / dir.x, 1.f / dir.y, 1.f / dir.z)
    };
}

static inline ALWAYS_INLINE Vec3 ray_at(Ray r, float t)
{
    return v3_add(r.origin, v3_scale(r.dir, t));
}

static inline void hit_set_normal(HitRecord *rec, Ray r, Vec3 outward_shading, Vec3 outward_geom)
{
    rec->front_face = v3_dot(r.dir, outward_shading) < 0.f;
    rec->shading_normal = rec->front_face ? outward_shading : v3_neg(outward_shading);
    rec->geom_normal = rec->front_face ? outward_geom : v3_neg(outward_geom);
}

#endif
