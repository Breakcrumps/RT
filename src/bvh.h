#ifndef BVH_H
#define BVH_H

#include "vec.h"
#include "primitives.h"
#include "type_aliases.h"

struct ray;
struct hit_record;

typedef struct aabb {
    Vec3 min, max;
} AABB;

// typedef struct bvh_node {
//     AABB bounds;
//     u32 right_child;
//     u32 first_tri, tri_count;
// } BVHNode;
typedef struct bvh_node {
    AABB bounds;
    union {
        u32 right_child, first_tri;
    };
    u32 tri_count;
} BVHNode;

typedef struct ray_stats {
    u64 aabb_tests, tri_tests;
} RayStats;

typedef struct bvh {
    BVHNode *nodes;
    u32 node_count, node_cap;

    Triangle *tris;
    u32 tri_count;

    AABB root_bounds;
    double build_time_sec;
} BVH;

void bvh_build(BVH *bvh, const Triangle *src_tris, u32 count);
void bvh_free(BVH *bvh);
bool bvh_hit(const BVH *bvh, struct ray r, float t_min, float t_max, struct hit_record *rec, RayStats *stats);
bool bvh_hit_any(const BVH *bvh, struct ray r, float t_min, float t_max, RayStats *stats);

#endif
