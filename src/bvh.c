#include "bvh.h"
#include "ray.h"
#include "macros.h"
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>
#include <omp.h>

constexpr int SAH_BINS = 12;
constexpr int LEAF_MAX_TRIS = 4;

static inline ALWAYS_INLINE AABB aabb_empty()
{
    return (AABB){
        .min = v3(FLT_MAX, FLT_MAX, FLT_MAX),
        .max = v3(-FLT_MAX, -FLT_MAX, -FLT_MAX)
    };
}

static inline ALWAYS_INLINE AABB aabb_grow_point(AABB b, Vec3 p)
{
    b.min = v3_min(b.min, p);
    b.max = v3_max(b.max, p);
    return b;
}

static inline ALWAYS_INLINE AABB aabb_grow_box(AABB a, AABB b)
{
    a.min = v3_min(a.min, b.min);
    a.max = v3_max(a.max, b.max);
    return a;
}

static inline float aabb_area(AABB b)
{
    Vec3 e = v3_sub(b.max, b.min);
    if (e.x <= 0.f && e.y <= 0.f && e.z <= 0.f)
        return 0.f;
    return 2.f * (e.x * e.y + e.y * e.z + e.z * e.x);
}

static inline AABB tri_bounds(const Triangle *t)
{
    AABB b = aabb_empty();
    b = aabb_grow_point(b, t->v0);
    b = aabb_grow_point(b, t->v1);
    b = aabb_grow_point(b, t->v2);
    Vec3 eps = v3(1e-5f, 1e-5f, 1e-5f);
    b.min = v3_sub(b.min, eps);
    b.max = v3_add(b.max, eps);
    return b;
}

static inline Vec3 tri_centroid(const Triangle *t)
{
    return v3_scale(v3_add(v3_add(t->v0, t->v1), t->v2), 1.f / 3.f);
}

// Быстрый Slab-тест AABB: возвращает дистанцию входа t_near или FLT_MAX при промахе
static inline float aabb_intersect(const AABB *b, Ray r, float t_min, float t_max)
{
    float t0 = t_min, t1 = t_max;
    for (int a = 0; a < 3; ++a) {
        float invD = r.inv_dir.v[a];
        float orig = r.origin.v[a];
        float s0 = (b->min.v[a] - orig) * invD;
        float s1 = (b->max.v[a] - orig) * invD;
        if (invD < 0.f) {
            float tmp = s0;
            s0 = s1;
            s1 = tmp;
        }
        if (s0 > t0)
            t0 = s0;
        if (s1 < t1)
            t1 = s1;
        if (t1 < t0)
            return FLT_MAX;
    }
    return t0;
}

typedef struct bin {
    AABB bounds;
    u32 count;
} Bin;

static u32 build_recursive(
    BVH *bvh, u32 *tri_indices, const AABB *all_bounds,
    const Vec3 *all_centroids, u32 start, u32 end
)
{
    u32 node_idx = bvh->node_count++;
    u32 count = end - start;

    AABB node_box = aabb_empty();
    AABB cent_box = aabb_empty();
    for (u32 i = start; i < end; i++) {
        u32 tid = tri_indices[i];
        node_box = aabb_grow_box(node_box, all_bounds[tid]);
        cent_box = aabb_grow_point(cent_box, all_centroids[tid]);
    }

    bvh->nodes[node_idx].bounds = node_box;

    if (count <= LEAF_MAX_TRIS) {
        bvh->nodes[node_idx].first_tri = start;
        bvh->nodes[node_idx].tri_count = count;
        bvh->nodes[node_idx].right_child = 0;
        return node_idx;
    }

    float best_cost = FLT_MAX;
    int best_axis = -1;
    float best_split_pos = 0.f;
    float parent_area = aabb_area(node_box);

    if (parent_area > 1e-9f) {
        for (int axis = 0; axis < 3; ++axis) {
            float c_min = cent_box.min.v[axis];
            float c_max = cent_box.max.v[axis];
            float extent = c_max - c_min;
            if (extent < 1e-6f)
                continue;

            Bin bins[SAH_BINS];
            for (int b = 0; b < SAH_BINS; ++b) {
                bins[b].bounds = aabb_empty();
                bins[b].count = 0;
            }

            float scale = SAH_BINS / extent;
            for (u32 i = start; i < end; i++) {
                u32 tid = tri_indices[i];
                int b = (all_centroids[tid].v[axis] - c_min) * scale;
                if (b < 0)
                    b = 0;
                if (b >= SAH_BINS)
                    b = SAH_BINS - 1;
                bins[b].count++;
                bins[b].bounds = aabb_grow_box(bins[b].bounds, all_bounds[tid]);
            }

            // Префиксные и суффиксные площади и счётчики для SAH_BINS - 1 плоскостей разреза
            float left_area[SAH_BINS - 1], right_area[SAH_BINS - 1];
            u32 left_count[SAH_BINS - 1], right_count[SAH_BINS - 1];

            AABB l_box = aabb_empty();
            u32 l_sum = 0;
            for (int i = 0; i < SAH_BINS - 1; i++) {
                l_sum += bins[i].count;
                l_box = aabb_grow_box(l_box, bins[i].bounds);
                left_count[i] = l_sum;
                left_area[i] = aabb_area(l_box);
            }

            AABB r_box = aabb_empty();
            u32 r_sum = 0;
            for (int i = SAH_BINS - 1; i > 0; --i) {
                r_sum += bins[i].count;
                r_box = aabb_grow_box(r_box, bins[i].bounds);
                right_count[i - 1] = r_sum;
                right_area[i - 1] = aabb_area(r_box);
            }

            float bin_width = extent / (float)SAH_BINS;
            for (int i = 0; i < SAH_BINS - 1; i++) {
                if (!left_count[i] || !right_count[i])
                    continue;
                float cost = .5f + (left_count[i] * left_area[i] + right_count[i] * right_area[i]) / parent_area;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = c_min + (i + 1) * bin_width;
                }
            }
        }
    }

    // Если разбиение невыгодно по SAH, делаем лист
    if (best_axis == -1 || best_cost >= count) {
        bvh->nodes[node_idx].first_tri = start;
        bvh->nodes[node_idx].tri_count = count;
        bvh->nodes[node_idx].right_child = 0;
        return node_idx;
    }

    // Разделение индексов на месте (Hoare partition)
    u32 i = start, j = end - 1;
    while (i <= j) {
        if (all_centroids[tri_indices[i]].v[best_axis] < best_split_pos) {
            i++;
        } else {
            u32 tmp = tri_indices[i];
            tri_indices[i] = tri_indices[j];
            tri_indices[j] = tmp;
            if (!j)
                break;
            j--;
        }
    }

    u32 mid = i;
    if (mid == start || mid == end) {
        mid = start + (count >> 1);
    }

    bvh->nodes[node_idx].tri_count = 0;
    bvh->nodes[node_idx].first_tri = 0;
    build_recursive(bvh, tri_indices, all_bounds, all_centroids, start, mid);
    u32 right_idx = build_recursive(bvh, tri_indices, all_bounds, all_centroids, mid, end);
    bvh->nodes[node_idx].right_child = right_idx;

    return node_idx;
}

void bvh_build(BVH *bvh, const Triangle *src_tris, u32 count)
{
    memset(bvh, 0, sizeof(*bvh));
    if (!count)
        return;

    double t0 = omp_get_wtime();

    bvh->tri_count = count;
    bvh->node_cap = count << 1;
    bvh->nodes = malloc(sizeof(BVHNode) * bvh->node_cap);
    bvh->tris = malloc(sizeof(Triangle) * count);

    u32 *indices = malloc(sizeof(u32) * count);
    AABB *bounds = malloc(sizeof(AABB) * count);
    Vec3 *centroids = malloc(sizeof(Vec3) * count);

    for (u32 i = 0; i < count; i++) {
        indices[i] = i;
        bounds[i] = tri_bounds(&src_tris[i]);
        centroids[i] = tri_centroid(&src_tris[i]);
    }

    build_recursive(bvh, indices, bounds, centroids, 0, count);

    // Перекладываем треугольники в порядок листьев BVH для линейной локальности кэша
    for (u32 i = 0; i < count; i++)
        bvh->tris[i] = src_tris[indices[i]];

    bvh->root_bounds = bvh->nodes[0].bounds;

    free(indices);
    free(bounds);
    free(centroids);

    bvh->build_time_sec = omp_get_wtime() - t0;
}

void bvh_free(BVH *bvh)
{
    free(bvh->nodes);
    free(bvh->tris);
    memset(bvh, 0, sizeof(*bvh));
}

bool bvh_hit(const BVH *bvh, Ray r, float t_min, float t_max, HitRecord *rec, RayStats *stats)
{
    if (!bvh || !bvh->node_count)
        return false;

    u32 stack[64];
    int stack_ptr = 0;
    stack[stack_ptr++] = 0;

    bool hit_anything = false;
    float closest = t_max;
    HitRecord temp;

    while (stack_ptr > 0)
    {
        u32 idx = stack[--stack_ptr];
        const BVHNode *node = &bvh->nodes[idx];

        if (stats)
            stats->aabb_tests++;
        if (aabb_intersect(&node->bounds, r, t_min, closest) == FLT_MAX)
            continue;

        if (node->tri_count > 0) {
            for (u32 i = 0; i < node->tri_count; i++) {
                if (stats)
                    stats->tri_tests++;
                if (hit_triangle(&bvh->tris[node->first_tri + i], r, t_min, closest, &temp)) {
                    hit_anything = true;
                    closest = temp.t;
                    *rec = temp;
                }
            }
        } else {
            // Ordered traversal: сначала проверяем ближайшего потомка, чтобы быстрее сужать closest
            u32 left_idx = idx + 1;
            u32 right_idx = node->right_child;

            if (stats)
                stats->aabb_tests += 2;
            float dist_l = aabb_intersect(&bvh->nodes[left_idx].bounds, r, t_min, closest);
            float dist_r = aabb_intersect(&bvh->nodes[right_idx].bounds, r, t_min, closest);

            if (dist_l < dist_r) {
                if (dist_r < FLT_MAX)
                    stack[stack_ptr++] = right_idx;
                if (dist_l < FLT_MAX)
                    stack[stack_ptr++] = left_idx;
            } else {
                if (dist_l < FLT_MAX)
                    stack[stack_ptr++] = left_idx;
                if (dist_r < FLT_MAX)
                    stack[stack_ptr++] = right_idx;
            }
        }
    }

    return hit_anything;
}

bool bvh_hit_any(const BVH *bvh, Ray r, float t_min, float t_max, RayStats *stats) {
    if (!bvh || !bvh->node_count)
        return false;

    u32 stack[64];
    int stack_ptr = 0;
    stack[stack_ptr++] = 0;
    HitRecord temp;

    while (stack_ptr > 0) {
        u32 idx = stack[--stack_ptr];
        const BVHNode *node = &bvh->nodes[idx];

        if (stats)
            stats->aabb_tests++;
        if (aabb_intersect(&node->bounds, r, t_min, t_max) == FLT_MAX)
            continue;

        if (node->tri_count > 0) {
            for (u32 i = 0; i < node->tri_count; i++) {
                if (stats)
                    stats->tri_tests++;
                if (hit_triangle(&bvh->tris[node->first_tri + i], r, t_min, t_max, &temp))
                    return true;
            }
        } else {
            stack[stack_ptr++] = node->right_child;
            stack[stack_ptr++] = idx + 1;
        }
    }
    return false;
}
