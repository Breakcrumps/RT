#define _USE_MATH_DEFINES
#include "caustics.h"
#include "scene.h"
#include "ray.h"
#include "camera.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <omp.h>

void caustics_init(CausticMap *cm, s32 width, s32 height, s32 target_quad_idx)
{
    memset(cm, 0, sizeof(*cm));
    cm->width = width;
    cm->height = height;
    cm->target_quad_idx = target_quad_idx;
    if (width > 0 && height > 0)
        cm->data = calloc((size_t)width * height * 3, sizeof(f32));
}

void caustics_free(CausticMap *cm)
{
    free(cm->data);
    memset(cm, 0, sizeof(*cm));
}

static inline f32 schlick_fresnel(f32 cosine, f32 ior)
{
    f32 r0 = (1.f - ior) / (1.f + ior);
    r0 = r0 * r0;
    const f32 m = 1.f - cosine;
    const f32 m2 = m * m;
    return r0 + (1.f - r0) * (m2 * m2 * m);
}

static inline Vec3 sample_aabb_point(AABB box, u32 *rng)
{
    return v3(
        box.min.x + rng_f32(rng) * (box.max.x - box.min.x),
        box.min.y + rng_f32(rng) * (box.max.y - box.min.y),
        box.min.z + rng_f32(rng) * (box.max.z - box.min.z)
    );
}

static f32 estimate_solid_angle(AABB box, Vec3 light_pos)
{
    const Vec3 center = v3_scale(v3_add(box.min, box.max), .5f);
    const Vec3 ext = v3_scale(v3_sub(box.max, box.min), .5f);
    const f32 r = v3_len(ext);
    const f32 d_sq = v3_len_sq(v3_sub(center, light_pos));
    if (d_sq <= r * r)
        return 4.f * (f32)M_PI;
    const f32 cos_theta = sqrtf(fmaxf(0.f, 1.f - (r * r) / d_sq));
    return 2.f * (f32)M_PI * (1.f - cos_theta);
}

static void blur_caustic_map(CausticMap *cm, s32 radius)
{
    if (radius <= 0 || !cm->data)
        return;

    const s32 w = cm->width;
    const s32 h = cm->height;
    f32 *tmp = calloc((size_t)w * h * 3, sizeof(f32));
    if (!tmp)
        return;

    const f32 sigma = radius * .5f;
    const f32 inv_2sigma2 = 1.f / (2.f * sigma * sigma);

    // Горизонтальный проход
    for (s32 y = 0; y < h; y++) {
        for (s32 x = 0; x < w; x++) {
            Vec3 acc = v3(0.f, 0.f, 0.f);
            f32 w_sum = 0.f;
            for (s32 dx = -radius; dx <= radius; dx++) {
                s32 sx = x + dx;
                if (sx < 0 || sx >= w)
                    continue;
                f32 weight = expf(-(dx * dx) * inv_2sigma2);
                size_t sidx = ((size_t)y * w + sx) * 3;
                acc.r += cm->data[sidx] * weight;
                acc.g += cm->data[sidx + 1] * weight;
                acc.b += cm->data[sidx + 2] * weight;
                w_sum += weight;
            }
            const size_t didx = ((size_t)y * w + x) * 3;
            const f32 inv_w = w_sum > 0.f ? 1.f / w_sum : 0.f;
            tmp[didx] = acc.r * inv_w;
            tmp[didx + 1] = acc.g * inv_w;
            tmp[didx + 2] = acc.b * inv_w;
        }
    }

    // Вертикальный проход
    for (s32 y = 0; y < h; y++) {
        for (s32 x = 0; x < w; x++) {
            Vec3 acc = v3(0.f, 0.f, 0.f);
            f32 w_sum = 0.f;
            for (s32 dy = -radius; dy <= radius; dy++) {
                s32 sy = y + dy;
                if (sy < 0 || sy >= h)
                    continue;
                f32 weight = expf(-(dy * dy) * inv_2sigma2);
                size_t sidx = ((size_t)sy * w + x) * 3;
                acc.r += tmp[sidx] * weight;
                acc.g += tmp[sidx + 1] * weight;
                acc.b += tmp[sidx + 2] * weight;
                w_sum += weight;
            }
            const size_t didx = ((size_t)y * w + x) * 3;
            const f32 inv_w = w_sum > 0.f ? 1.f / w_sum : 0.f;
            cm->data[didx] = acc.r * inv_w;
            cm->data[didx + 1] = acc.g * inv_w;
            cm->data[didx + 2] = acc.b * inv_w;
        }
    }

    free(tmp);
}

void caustics_build(CausticMap *cm, const Scene *sc, u32 photon_count, s32 blur_radius)
{
    if (!cm || !cm->data || cm->target_quad_idx < 0 || cm->target_quad_idx >= sc->quad_count)
        return;
    if (sc->light_count == 0 || photon_count == 0)
        return;

    AABB target_box = {
        .min = v3(FLT_MAX, FLT_MAX, FLT_MAX),
        .max = v3(-FLT_MAX, -FLT_MAX, -FLT_MAX)
    };
    bool has_glass = false;

    if (
        sc->mesh_bvh.node_count > 0 && sc->mesh_mat_id >= 0 &&
        sc->materials[sc->mesh_mat_id].type == MAT_DIELECTRIC
    ) {
        target_box.min = v3_min(target_box.min, sc->mesh_bvh.root_bounds.min);
        target_box.max = v3_max(target_box.max, sc->mesh_bvh.root_bounds.max);
        has_glass = true;
    }

    for (s32 i = 0; i < sc->sphere_count; i++) {
        if (sc->materials[sc->spheres[i].mat_id].type == MAT_DIELECTRIC) {
            const Vec3 r_vec = v3(sc->spheres[i].radius, sc->spheres[i].radius, sc->spheres[i].radius);
            target_box.min = v3_min(target_box.min, v3_sub(sc->spheres[i].center, r_vec));
            target_box.max = v3_max(target_box.max, v3_add(sc->spheres[i].center, r_vec));
            has_glass = true;
        }
    }

    for (s32 i = 0; i < sc->box_count; i++) {
        if (sc->materials[sc->boxes[i].mat_id].type == MAT_DIELECTRIC) {
            target_box.min = v3_min(target_box.min, sc->boxes[i].min);
            target_box.max = v3_max(target_box.max, sc->boxes[i].max);
            has_glass = true;
        }
    }

    for (s32 i = 0; i < sc->tri_count; i++) {
        if (sc->materials[sc->tris[i].mat_id].type == MAT_DIELECTRIC) {
            target_box.min = v3_min(target_box.min, v3_min(sc->tris[i].v0, v3_min(sc->tris[i].v1, sc->tris[i].v2)));
            target_box.max = v3_max(target_box.max, v3_max(sc->tris[i].v0, v3_max(sc->tris[i].v1, sc->tris[i].v2)));
            has_glass = true;
        }
    }

    for (s32 i = 0; i < sc->quad_count; i++) {
        if (!sc->quads[i].unbounded && sc->materials[sc->quads[i].mat_id].type == MAT_DIELECTRIC) {
            const Vec3 p0 = sc->quads[i].q;
            const Vec3 p1 = v3_add(p0, sc->quads[i].u_vec);
            const Vec3 p2 = v3_add(p0, sc->quads[i].v_vec);
            const Vec3 p3 = v3_add(p1, sc->quads[i].v_vec);
            target_box.min = v3_min(target_box.min, v3_min(p0, v3_min(p1, v3_min(p2, p3))));
            target_box.max = v3_max(target_box.max, v3_max(p0, v3_max(p1, v3_max(p2, p3))));
            has_glass = true;
        }
    }

    if (!has_glass)
        return;

    const f64 t0 = omp_get_wtime();
    memset(cm->data, 0, (size_t)cm->width * cm->height * 3 * sizeof(f32));

    const Quad *floor_quad = &sc->quads[cm->target_quad_idx];
    f32 quad_area = v3_len(v3_cross(floor_quad->u_vec, floor_quad->v_vec));
    f32 cell_area = quad_area / (f32)(cm->width * cm->height);
    if (cell_area <= 1e-9f)
        return;

    // Немного расширил целевой AABB, чтобы захватить скользящие лучи по краям
    Vec3 pad = v3(.05f, .05f, .05f);
    target_box.min = v3_sub(target_box.min, pad);
    target_box.max = v3_add(target_box.max, pad);

    const Vec3 box_ext = v3_sub(target_box.max, target_box.min);
    const f32 proj_area = fmaxf(box_ext.x * box_ext.z, .5f * (box_ext.x * box_ext.y + box_ext.y * box_ext.z));

    for (s32 li = 0; li < sc->light_count; li++) {
        const Light *lt = &sc->lights[li];

        Vec3 base_power;
        if (lt->type == LIGHT_POINT) {
            f32 omega = estimate_solid_angle(target_box, lt->pos);
            base_power = v3_scale(lt->color, lt->intensity * omega / (f32)photon_count);
        } else {
            base_power = v3_scale(lt->color, lt->intensity * proj_area / (f32)photon_count);
        }

        #pragma omp parallel
        {
            u32 rng = (u32)(omp_get_thread_num() * 747796405u + li * 2891336453u + 12345u) | 1u;

            #pragma omp for schedule(static)
            for (u32 p = 0; p < photon_count; p++) {
                Vec3 aim = sample_aabb_point(target_box, &rng);
                Ray r;
                if (lt->type == LIGHT_POINT) {
                    Vec3 dir = v3_norm(v3_sub(aim, lt->pos));
                    r = ray(lt->pos, dir);
                } else {
                    Vec3 orig = v3_add(aim, v3_scale(lt->dir, 10.f));
                    r = ray(orig, v3_neg(lt->dir));
                }

                Vec3 flux = base_power;
                bool passed_glass = false;

                for (s32 bounce = 0; bounce < sc->max_depth; bounce++) {
                    HitRecord rec;
                    if (!scene_hit(sc, r, 1e-4f, FLT_MAX, &rec, NULL))
                        break;

                    const Material *mat = &sc->materials[rec.mat_id];

                    if (mat->type == MAT_DIELECTRIC) {
                        passed_glass = true;
                        const f32 eta = rec.front_face ? (1.f / mat->ior) : mat->ior;
                        const f32 cos_theta = fminf(v3_dot(v3_neg(r.dir), rec.shading_normal), 1.f);
                        const f32 sin_theta = sqrtf(fmaxf(0.f, 1.f - cos_theta * cos_theta));
                        const bool cannot_refract = (eta * sin_theta) > 1.f;
                        const f32 reflect_chance = cannot_refract ? 1.f : schlick_fresnel(cos_theta, mat->ior);

                        flux = v3_mul(flux, mat->albedo);

                        if (cannot_refract || rng_f32(&rng) < reflect_chance) {
                            const Vec3 refl = v3_norm(v3_reflect(r.dir, rec.shading_normal));
                            r = ray(v3_add(rec.p, v3_scale(rec.shading_normal, 1e-4f)), refl);
                        } else {
                            const Vec3 refr = v3_norm(v3_refract(r.dir, rec.shading_normal, eta, cos_theta));
                            r = ray(v3_sub(rec.p, v3_scale(rec.shading_normal, 1e-4f)), refr);
                        }
                    } else if (mat->type == MAT_METAL) {
                        passed_glass = true;
                        const Vec3 refl = v3_norm(v3_reflect(r.dir, rec.shading_normal));
                        flux = v3_mul(flux, mat->albedo);
                        r = ray(v3_add(rec.p, v3_scale(rec.shading_normal, 1e-4f)), refl);
                    } else {
                        // Попали в диффузную поверхность: если это целевая плоскость после стекла — пишем в карту.
                        if (passed_glass) {
                            HitRecord qrec;
                            if (
                                hit_quad(floor_quad, r, 1e-4f, rec.t + 1e-3f, &qrec)
                                && fabsf(qrec.t - rec.t) < 2e-3f
                            )
                            {
                                const s32 px = qrec.u * cm->width;
                                const s32 py = qrec.v * cm->height;
                                if (px >= 0 && px < cm->width && py >= 0 && py < cm->height) {
                                    // Перевод потока в освещённость (Flux / CellArea) / PI
                                    const f32 scale = 1.f / (cell_area * (f32)M_PI);
                                    const size_t idx = ((size_t)py * cm->width + px) * 3;
                                    #pragma omp atomic
                                    cm->data[idx] += flux.r * scale;
                                    #pragma omp atomic
                                    cm->data[idx + 1] += flux.g * scale;
                                    #pragma omp atomic
                                    cm->data[idx + 2] += flux.b * scale;
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }
    }

    blur_caustic_map(cm, blur_radius);
    cm->gen_time_sec = omp_get_wtime() - t0;
}

Vec3 caustics_sample(const CausticMap *cm, f32 u, f32 v)
{
    if (!cm || !cm->data || cm->width <= 0 || cm->height <= 0)
        return v3(0.f, 0.f, 0.f);
    if (u < 0.f || u > 1.f || v < 0.f || v > 1.f)
        return v3(0.f, 0.f, 0.f);

    const f32 fx = u * cm->width - .5f;
    const f32 fy = v * cm->height - .5f;
    s32 x0 = floorf(fx);
    s32 y0 = floorf(fy);
    const f32 tx = fx - x0;
    const f32 ty = fy - y0;

    const s32 x1 = (x0 + 1 < cm->width) ? x0 + 1 : cm->width - 1;
    const s32 y1 = (y0 + 1 < cm->height) ? y0 + 1 : cm->height - 1;
    if (x0 < 0)
        x0 = 0;
    if (y0 < 0)
        y0 = 0;

    const f32 *c00 = &cm->data[((size_t)y0 * cm->width + x0) * 3];
    const f32 *c10 = &cm->data[((size_t)y0 * cm->width + x1) * 3];
    const f32 *c01 = &cm->data[((size_t)y1 * cm->width + x0) * 3];
    const f32 *c11 = &cm->data[((size_t)y1 * cm->width + x1) * 3];

    const f32 w00 = (1.f - tx) * (1.f - ty);
    const f32 w10 = tx * (1.f - ty);
    const f32 w01 = (1.f - tx) * ty;
    const f32 w11 = tx * ty;

    return v3(
        w00 * c00[0] + w10 * c10[0] + w01 * c01[0] + w11 * c11[0],
        w00 * c00[1] + w10 * c10[1] + w01 * c01[1] + w11 * c11[1],
        w00 * c00[2] + w10 * c10[2] + w01 * c01[2] + w11 * c11[2]
    );
}
