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

void caustics_init(CausticMap *cm, int width, int height, int target_quad_idx)
{
    memset(cm, 0, sizeof(*cm));
    cm->width = width;
    cm->height = height;
    cm->target_quad_idx = target_quad_idx;
    if (width > 0 && height > 0)
        cm->data = calloc((size_t)width * height * 3, sizeof(float));
}

void caustics_free(CausticMap *cm)
{
    free(cm->data);
    memset(cm, 0, sizeof(*cm));
}

static inline float schlick_fresnel(float cosine, float ior)
{
    float r0 = (1.f - ior) / (1.f + ior);
    r0 = r0 * r0;
    float m = 1.f - cosine;
    float m2 = m * m;
    return r0 + (1.f - r0) * (m2 * m2 * m);
}

static inline Vec3 sample_aabb_point(AABB box, u32 *rng)
{
    return v3(
        box.min.x + rng_float(rng) * (box.max.x - box.min.x),
        box.min.y + rng_float(rng) * (box.max.y - box.min.y),
        box.min.z + rng_float(rng) * (box.max.z - box.min.z)
    );
}

static float estimate_solid_angle(AABB box, Vec3 light_pos)
{
    Vec3 center = v3_scale(v3_add(box.min, box.max), .5f);
    Vec3 ext = v3_scale(v3_sub(box.max, box.min), .5f);
    float r = v3_len(ext);
    float d_sq = v3_len_sq(v3_sub(center, light_pos));
    if (d_sq <= r * r)
        return 4.f * (float)M_PI;
    float cos_theta = sqrtf(fmaxf(0.f, 1.f - (r * r) / d_sq));
    return 2.f * (float)M_PI * (1.f - cos_theta);
}

static void blur_caustic_map(CausticMap *cm, int radius)
{
    if (radius <= 0 || !cm->data)
        return;

    int w = cm->width;
    int h = cm->height;
    float *tmp = calloc((size_t)w * h * 3, sizeof(float));
    if (!tmp)
        return;

    float sigma = radius * .5f;
    float inv_2sigma2 = 1.f / (2.f * sigma * sigma);

    // Горизонтальный проход
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            Vec3 acc = v3(0.f, 0.f, 0.f);
            float w_sum = 0.f;
            for (int dx = -radius; dx <= radius; dx++) {
                int sx = x + dx;
                if (sx < 0 || sx >= w)
                    continue;
                float weight = expf(-(dx * dx) * inv_2sigma2);
                size_t sidx = ((size_t)y * w + sx) * 3;
                acc.r += cm->data[sidx] * weight;
                acc.g += cm->data[sidx + 1] * weight;
                acc.b += cm->data[sidx + 2] * weight;
                w_sum += weight;
            }
            size_t didx = ((size_t)y * w + x) * 3;
            float inv_w = w_sum > 0.f ? 1.f / w_sum : 0.f;
            tmp[didx] = acc.r * inv_w;
            tmp[didx + 1] = acc.g * inv_w;
            tmp[didx + 2] = acc.b * inv_w;
        }
    }

    // Вертикальный проход
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            Vec3 acc = v3(0.f, 0.f, 0.f);
            float w_sum = 0.f;
            for (int dy = -radius; dy <= radius; dy++) {
                int sy = y + dy;
                if (sy < 0 || sy >= h)
                    continue;
                float weight = expf(-(dy * dy) * inv_2sigma2);
                size_t sidx = ((size_t)sy * w + x) * 3;
                acc.r += tmp[sidx] * weight;
                acc.g += tmp[sidx + 1] * weight;
                acc.b += tmp[sidx + 2] * weight;
                w_sum += weight;
            }
            size_t didx = ((size_t)y * w + x) * 3;
            float inv_w = w_sum > 0.f ? 1.f / w_sum : 0.f;
            cm->data[didx] = acc.r * inv_w;
            cm->data[didx + 1] = acc.g * inv_w;
            cm->data[didx + 2] = acc.b * inv_w;
        }
    }

    free(tmp);
}

void caustics_build(CausticMap *cm, const Scene *sc, u32 photon_count, int blur_radius)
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
    )
    {
        target_box.min = v3_min(target_box.min, sc->mesh_bvh.root_bounds.min);
        target_box.max = v3_max(target_box.max, sc->mesh_bvh.root_bounds.max);
        has_glass = true;
    }

    for (int i = 0; i < sc->sphere_count; i++) {
        if (sc->materials[sc->spheres[i].mat_id].type == MAT_DIELECTRIC) {
            Vec3 r_vec = v3(sc->spheres[i].radius, sc->spheres[i].radius, sc->spheres[i].radius);
            target_box.min = v3_min(target_box.min, v3_sub(sc->spheres[i].center, r_vec));
            target_box.max = v3_max(target_box.max, v3_add(sc->spheres[i].center, r_vec));
            has_glass = true;
        }
    }

    for (int i = 0; i < sc->box_count; i++) {
        if (sc->materials[sc->boxes[i].mat_id].type == MAT_DIELECTRIC) {
            target_box.min = v3_min(target_box.min, sc->boxes[i].min);
            target_box.max = v3_max(target_box.max, sc->boxes[i].max);
            has_glass = true;
        }
    }

    for (int i = 0; i < sc->tri_count; i++) {
        if (sc->materials[sc->tris[i].mat_id].type == MAT_DIELECTRIC) {
            target_box.min = v3_min(target_box.min, v3_min(sc->tris[i].v0, v3_min(sc->tris[i].v1, sc->tris[i].v2)));
            target_box.max = v3_max(target_box.max, v3_max(sc->tris[i].v0, v3_max(sc->tris[i].v1, sc->tris[i].v2)));
            has_glass = true;
        }
    }

    for (int i = 0; i < sc->quad_count; i++) {
        if (!sc->quads[i].unbounded && sc->materials[sc->quads[i].mat_id].type == MAT_DIELECTRIC) {
            Vec3 p0 = sc->quads[i].q;
            Vec3 p1 = v3_add(p0, sc->quads[i].u_vec);
            Vec3 p2 = v3_add(p0, sc->quads[i].v_vec);
            Vec3 p3 = v3_add(p1, sc->quads[i].v_vec);
            target_box.min = v3_min(target_box.min, v3_min(p0, v3_min(p1, v3_min(p2, p3))));
            target_box.max = v3_max(target_box.max, v3_max(p0, v3_max(p1, v3_max(p2, p3))));
            has_glass = true;
        }
    }

    if (!has_glass)
        return;

    double t0 = omp_get_wtime();
    memset(cm->data, 0, (size_t)cm->width * cm->height * 3 * sizeof(float));

    const Quad *floor_quad = &sc->quads[cm->target_quad_idx];
    float quad_area = v3_len(v3_cross(floor_quad->u_vec, floor_quad->v_vec));
    float cell_area = quad_area / (float)(cm->width * cm->height);
    if (cell_area <= 1e-9f)
        return;

    // Немного расширил целевой AABB, чтобы захватить скользящие лучи по краям
    Vec3 pad = v3(.05f, .05f, .05f);
    target_box.min = v3_sub(target_box.min, pad);
    target_box.max = v3_add(target_box.max, pad);

    Vec3 box_ext = v3_sub(target_box.max, target_box.min);
    float proj_area = fmaxf(box_ext.x * box_ext.z, .5f * (box_ext.x * box_ext.y + box_ext.y * box_ext.z));

    for (int li = 0; li < sc->light_count; li++) {
        const Light *lt = &sc->lights[li];

        Vec3 base_power;
        if (lt->type == LIGHT_POINT) {
            float omega = estimate_solid_angle(target_box, lt->pos_or_dir);
            base_power = v3_scale(lt->color, lt->intensity * omega / (float)photon_count);
        } else {
            base_power = v3_scale(lt->color, lt->intensity * proj_area / (float)photon_count);
        }

        #pragma omp parallel
        {
            u32 rng = (u32)(omp_get_thread_num() * 747796405u + li * 2891336453u + 12345u) | 1u;

            #pragma omp for schedule(static)
            for (u32 p = 0; p < photon_count; p++) {
                Vec3 aim = sample_aabb_point(target_box, &rng);
                Ray r;
                if (lt->type == LIGHT_POINT) {
                    Vec3 dir = v3_norm(v3_sub(aim, lt->pos_or_dir));
                    r = ray(lt->pos_or_dir, dir);
                } else {
                    Vec3 orig = v3_add(aim, v3_scale(lt->pos_or_dir, 10.f));
                    r = ray(orig, v3_neg(lt->pos_or_dir));
                }

                Vec3 flux = base_power;
                bool passed_glass = false;

                for (int bounce = 0; bounce < sc->max_depth; bounce++) {
                    HitRecord rec;
                    if (!scene_hit(sc, r, 1e-4f, FLT_MAX, &rec, NULL))
                        break;

                    const Material *mat = &sc->materials[rec.mat_id];

                    if (mat->type == MAT_DIELECTRIC) {
                        passed_glass = true;
                        float eta = rec.front_face ? (1.f / mat->ior) : mat->ior;
                        float cos_theta = fminf(v3_dot(v3_neg(r.dir), rec.shading_normal), 1.f);
                        float sin_theta = sqrtf(fmaxf(0.f, 1.f - cos_theta * cos_theta));
                        bool cannot_refract = (eta * sin_theta) > 1.f;
                        float reflect_chance = cannot_refract ? 1.f : schlick_fresnel(cos_theta, mat->ior);

                        flux = v3_mul(flux, mat->albedo);

                        if (cannot_refract || rng_float(&rng) < reflect_chance) {
                            Vec3 refl = v3_norm(v3_reflect(r.dir, rec.shading_normal));
                            r = ray(v3_add(rec.p, v3_scale(rec.shading_normal, 1e-4f)), refl);
                        } else {
                            Vec3 refr = v3_norm(v3_refract(r.dir, rec.shading_normal, eta, cos_theta));
                            r = ray(v3_sub(rec.p, v3_scale(rec.shading_normal, 1e-4f)), refr);
                        }
                    } else if (mat->type == MAT_METAL) {
                        passed_glass = true;
                        Vec3 refl = v3_norm(v3_reflect(r.dir, rec.shading_normal));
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
                                int px = qrec.u * cm->width;
                                int py = qrec.v * cm->height;
                                if (px >= 0 && px < cm->width && py >= 0 && py < cm->height) {
                                    // Перевод потока в освещённость (Flux / CellArea) / PI
                                    float scale = 1.f / (cell_area * (float)M_PI);
                                    size_t idx = ((size_t)py * cm->width + px) * 3;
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

Vec3 caustics_sample(const CausticMap *cm, float u, float v)
{
    if (!cm || !cm->data || cm->width <= 0 || cm->height <= 0)
        return v3(0.f, 0.f, 0.f);
    if (u < 0.f || u > 1.f || v < 0.f || v > 1.f)
        return v3(0.f, 0.f, 0.f);

    float fx = u * cm->width - .5f;
    float fy = v * cm->height - .5f;
    int x0 = floorf(fx);
    int y0 = floorf(fy);
    float tx = fx - x0;
    float ty = fy - y0;

    int x1 = x0 + 1 < cm->width ? x0 + 1 : cm->width - 1;
    int y1 = y0 + 1 < cm->height ? y0 + 1 : cm->height - 1;
    if (x0 < 0)
        x0 = 0;
    if (y0 < 0)
        y0 = 0;

    const float *c00 = &cm->data[((size_t)y0 * cm->width + x0) * 3];
    const float *c10 = &cm->data[((size_t)y0 * cm->width + x1) * 3];
    const float *c01 = &cm->data[((size_t)y1 * cm->width + x0) * 3];
    const float *c11 = &cm->data[((size_t)y1 * cm->width + x1) * 3];

    float w00 = (1.f - tx) * (1.f - ty);
    float w10 = tx * (1.f - ty);
    float w01 = (1.f - tx) * ty;
    float w11 = tx * ty;

    return v3(
        w00 * c00[0] + w10 * c10[0] + w01 * c01[0] + w11 * c11[0],
        w00 * c00[1] + w10 * c10[1] + w01 * c01[1] + w11 * c11[1],
        w00 * c00[2] + w10 * c10[2] + w01 * c01[2] + w11 * c11[2]
    );
}
