#ifndef PRIMITIVES_H
#define PRIMITIVES_H

#include "vec.h"

struct ray;
struct hit_record;

typedef struct sphere {
    Vec3 center;
    float radius;
    int mat_id;
} Sphere;

typedef struct quad {
    Vec3 q;
    Vec3 u_vec, v_vec;
    Vec3 normal;
    Vec3 w; // normal / dot(normal, normal) for planar projection
    float d; // dot(normal, q)
    int mat_id;
    bool unbounded;
} Quad;

typedef struct triangle {
    Vec3 v0, v1, v2;
    Vec3 n0, n1, n2;
    Vec2 uv0, uv1, uv2;
    bool has_vertex_normals;
    int mat_id;
} Triangle;

typedef struct box {
    Vec3 min, max;
    int mat_id;
} Box;

Quad quad(Vec3 q, Vec3 u_vec, Vec3 v_vec, bool unbounded, int mat_id);

bool hit_sphere(const Sphere *s, struct ray r, float t_min, float t_max, struct hit_record *rec);
bool hit_quad(const Quad *q, struct ray r, float t_min, float t_max, struct hit_record *rec);
bool hit_triangle(const Triangle *tri, struct ray r, float t_min, float t_max, struct hit_record *rec);
bool hit_box(const Box *b, struct ray r, float t_min, float t_max, struct hit_record *rec);

#endif
