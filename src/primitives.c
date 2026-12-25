#define _USE_MATH_DEFINES
#include "primitives.h"
#include "ray.h"
#include <math.h>

Quad quad(Vec3 q, Vec3 u_vec, Vec3 v_vec, bool unbounded, s32 mat_id)
{
    const Vec3 n = v3_cross(u_vec, v_vec);
    const Vec3 normal = v3_norm(n);
    return (Quad){
        .q = q,
        .u_vec = u_vec,
        .v_vec = v_vec,
        .normal = normal,
        .w = v3_scale(n, 1.f / v3_dot(n, n)),
        .d = v3_dot(normal, q),
        .unbounded = unbounded,
        .mat_id = mat_id
    };
}

bool hit_sphere(const Sphere *s, Ray r, f32 t_min, f32 t_max, HitRecord *rec)
{
    const Vec3 oc = v3_sub(r.origin, s->center);
    const f32 b = v3_dot(oc, r.dir);
    const f32 c = v3_len_sq(oc) - s->radius * s->radius;
    const f32 disc = b * b - c;
    if (disc < 0.f)
        return false;

    const f32 sqrtd = sqrtf(disc);
    f32 root = -b - sqrtd;
    if (root < t_min || root > t_max) {
        root = -b + sqrtd;
        if (root < t_min || root > t_max)
            return false;
    }

    rec->t = root;
    rec->p = ray_at(r, root);
    const Vec3 outward = v3_scale(v3_sub(rec->p, s->center), 1.f / s->radius);
    hit_set_normal(rec, r, outward, outward);

    const f32 theta = acosf(fmaxf(-1.f, fminf(1.f, -outward.y)));
    const f32 phi = atan2f(-outward.z, outward.x) + (f32)M_PI;
    rec->u = phi / (2.f * (f32)M_PI);
    rec->v = theta / (f32)M_PI;
    rec->mat_id = s->mat_id;
    return true;
}

bool hit_quad(const Quad *q, Ray r, f32 t_min, f32 t_max, HitRecord *rec)
{
    const f32 denom = v3_dot(q->normal, r.dir);
    if (fabsf(denom) < 1e-7f)
        return false;

    const f32 t = (q->d - v3_dot(q->normal, r.origin)) / denom;
    if (t < t_min || t > t_max)
        return false;

    const Vec3 p = ray_at(r, t);
    const Vec3 planar = v3_sub(p, q->q);
    const f32 alpha = v3_dot(q->w, v3_cross(planar, q->v_vec));
    const f32 beta = v3_dot(q->w, v3_cross(q->u_vec, planar));

    if (!q->unbounded) {
        if (alpha < 0.f || alpha > 1.f || beta < 0.f || beta > 1.f)
            return false;
        rec->u = alpha;
        rec->v = beta;
    } else {
        rec->u = alpha - floorf(alpha);
        rec->v = beta - floorf(beta);
    }

    rec->t = t;
    rec->p = p;
    hit_set_normal(rec, r, q->normal, q->normal);
    rec->mat_id = q->mat_id;
    return true;
}

bool hit_box(const Box *b, Ray r, f32 t_min, f32 t_max, HitRecord *rec)
{
    f32 t0 = t_min, t1 = t_max;
    s32 hit_axis = -1;
    bool hit_max_slab = false;

    for (s32 a = 0; a < 3; a++) {
        const f32 invD = r.inv_dir.v[a];
        const f32 orig = r.origin.v[a];
        f32 slab0 = (b->min.v[a] - orig) * invD;
        f32 slab1 = (b->max.v[a] - orig) * invD;
        bool swapped = false;

        if (invD < 0.f) {
            f32 tmp = slab0;
            slab0 = slab1;
            slab1 = tmp;
            swapped = true;
        }

        if (slab0 > t0) {
            t0 = slab0;
            hit_axis = a;
            hit_max_slab = swapped;
        }
        if (slab1 < t1)
            t1 = slab1;
        if (t1 < t0)
            return false;
    }

    if (hit_axis == -1)
        return false;

    rec->t = t0;
    rec->p = ray_at(r, t0);

    Vec3 outward = v3(0.f, 0.f, 0.f);
    outward.v[hit_axis] = hit_max_slab ? 1.f : -1.f;
    hit_set_normal(rec, r, outward, outward);

    const s32 u_axis = (hit_axis + 1) % 3;
    const s32 v_axis = (hit_axis + 2) % 3;
    rec->u = (rec->p.v[u_axis] - b->min.v[u_axis]) / (b->max.v[u_axis] - b->min.v[u_axis]);
    rec->v = (rec->p.v[v_axis] - b->min.v[v_axis]) / (b->max.v[v_axis] - b->min.v[v_axis]);
    rec->mat_id = b->mat_id;
    return true;
}

bool hit_triangle(const Triangle *tri, Ray r, f32 t_min, f32 t_max, HitRecord *rec)
{
    const Vec3 e1 = v3_sub(tri->v1, tri->v0);
    const Vec3 e2 = v3_sub(tri->v2, tri->v0);
    const Vec3 pvec = v3_cross(r.dir, e2);
    const f32 det = v3_dot(e1, pvec);

    if (fabsf(det) < 1e-8f)
        return false;
    const f32 inv_det = 1.f / det;

    const Vec3 tvec = v3_sub(r.origin, tri->v0);
    const f32 u = v3_dot(tvec, pvec) * inv_det;
    if (u < 0.f || u > 1.f)
        return false;

    const Vec3 qvec = v3_cross(tvec, e1);
    const f32 v = v3_dot(r.dir, qvec) * inv_det;
    if (v < 0.f || u + v > 1.f)
        return false;

    const f32 t = v3_dot(e2, qvec) * inv_det;
    if (t < t_min || t > t_max)
        return false;

    const f32 w = 1.f - u - v;
    rec->t = t;
    rec->p = ray_at(r, t);
    rec->u = w * tri->uv0.x + u * tri->uv1.x + v * tri->uv2.x;
    rec->v = w * tri->uv0.y + u * tri->uv1.y + v * tri->uv2.y;

    const Vec3 geom_outward = v3_norm(v3_cross(e1, e2));
    const Vec3 shading_outward = tri->has_vertex_normals
        ? v3_norm(v3_add(
            v3_scale(tri->n0, w),
            v3_add(v3_scale(tri->n1, u), v3_scale(tri->n2, v))
        ))
        : geom_outward;

    hit_set_normal(rec, r, geom_outward, shading_outward);
    rec->mat_id = tri->mat_id;
    return true;
}
