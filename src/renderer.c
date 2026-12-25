#define _USE_MATH_DEFINES
#include "bvh.h"
#include "renderer.h"
#include "vec.h"
#include "camera.h"
#include "scene.h"
#include "ray.h"
#include <math.h>
#include <float.h>

static inline Vec3 random_in_unit_sphere(u32 *rng)
{
    while (true) {
        const Vec3 p = v3(
            rng_f32(rng) * 2.f - 1.f,
            rng_f32(rng) * 2.f - 1.f,
            rng_f32(rng) * 2.f - 1.f
        );
        if (v3_len_sq(p) < 1.f)
            return p;
    }
}

static inline f32 schlick_fresnel(f32 cosine, f32 ior)
{
    f32 r0 = (1.f - ior) / (1.f + ior);
    r0 = r0 * r0;
    const f32 m = 1.f - cosine;
    const f32 m2 = m * m;
    return r0 + (1.f - r0) * (m2 * m2 * m);
}

static Vec3 eval_direct_lighting(
    const Scene *sc, const HitRecord *rec, const Material *mat,
    Vec3 view_dir, u32 *rng, RayStats *stats
)
{
    Vec3 total = v3(0.f, 0.f, 0.f);
    const Vec3 shadow_orig = v3_add(rec->p, v3_scale(rec->geom_normal, 1e-4f));
    const Vec3 diff = v3_scale(mat->albedo, 1.f / (f32)M_PI);
    const f32 spec_norm = (mat->shininess + 8.f) / (8.f * (f32)M_PI);

    for (s32 i = 0; i < sc->light_count; i++) {
        const Light *lt = &sc->lights[i];
        const s32 samples = (lt->type == LIGHT_POINT && lt->radius > 0.f) ? sc->shadow_samples : 1;
        Vec3 light_acc = v3(0.f, 0.f, 0.f);
        const Vec3 light_pow = v3_scale(lt->color, lt->intensity);

        for (s32 s = 0; s < samples; s++) {
            Vec3 l_dir;
            f32 max_dist;
            f32 attenuation = 1.f;

            if (lt->type == LIGHT_DIRECTIONAL) {
                l_dir = lt->dir;
                max_dist = FLT_MAX;
            } else {
                Vec3 target = lt->pos;
                if (lt->radius > 0.f) {
                    target = v3_add(target, v3_scale(random_in_unit_sphere(rng), lt->radius));
                }
                const Vec3 to_light = v3_sub(target, shadow_orig);
                const f32 dist_sq = v3_len_sq(to_light);
                max_dist = sqrtf(dist_sq);
                l_dir = v3_scale(to_light, 1.f / max_dist);
                attenuation = 1.f / (1.f + .09f * max_dist + .032f * dist_sq);
            }

            const f32 ndotl = v3_dot(rec->shading_normal, l_dir);
            if (ndotl <= 0.f)
                continue;

            const Ray shadow_ray = ray(shadow_orig, l_dir);
            const Vec3 shadow_color = scene_shadow_tint(sc, shadow_ray, 1e-4f, max_dist - 1e-3f, stats);
            if (shadow_color.x <= 0.f && shadow_color.y <= 0.f && shadow_color.z <= 0.f)
                continue;

            // Lambert diffuse + normalized Blinn-Phong specular
            const Vec3 half_vec = v3_norm(v3_add(l_dir, view_dir));
            const f32 ndoth = fmaxf(0.f, v3_dot(rec->shading_normal, half_vec));
            const f32 spec_val = mat->ks * spec_norm * powf(ndoth, mat->shininess);

            const Vec3 brdf = v3_add(diff, v3(spec_val, spec_val, spec_val));
            Vec3 radiance = v3_scale(light_pow, attenuation * ndotl);
            radiance = v3_mul(radiance, shadow_color);
            light_acc = v3_add(light_acc, v3_mul(brdf, radiance));
        }

        total = v3_add(total, v3_scale(light_acc, 1.f / samples));
    }

    // Subtle ambient fill so unlit shadow sides are not pitch black
    const Vec3 ambient = v3_scale(mat->albedo, .06f);
    if (sc->caustics.data && rec->is_caustic_receiver) {
        Vec3 c_irr = caustics_sample(&sc->caustics, rec->u, rec->v);
        total = v3_add(total, v3_mul(mat->albedo, c_irr));
    }
    return v3_add(total, ambient);
}

Vec3 trace_ray(const Scene *sc, Ray r, s32 depth, u32 *rng, RayStats *stats)
{
    if (depth <= 0)
        return v3(0.f, 0.f, 0.f);

    HitRecord rec;
    if (!scene_hit(sc, r, 1e-4f, FLT_MAX, &rec, stats)) {
        const f32 t = .5f * (r.dir.y + 1.f);
        return v3_add(v3_scale(sc->bg_bottom, 1.f - t), v3_scale(sc->bg_top, t));
    }

    const Material *mat = &sc->materials[rec.mat_id];
    const Vec3 view_dir = v3_neg(r.dir);

    if (mat->type == MAT_DIFFUSE)
        return eval_direct_lighting(sc, &rec, mat, view_dir, rng, stats);

    if (mat->type == MAT_METAL) {
        Vec3 reflected = v3_reflect(r.dir, rec.shading_normal);
        if (mat->fuzz > 0.f)
            reflected = v3_add(reflected, v3_scale(random_in_unit_sphere(rng), mat->fuzz));
        reflected = v3_norm(reflected);
        if (v3_dot(reflected, rec.geom_normal) <= 0.f)
            return v3(0.f, 0.f, 0.f);

        const Ray scat = ray(v3_add(rec.p, v3_scale(rec.geom_normal, 1e-4f)), reflected);
        return v3_mul(mat->albedo, trace_ray(sc, scat, depth - 1, rng, stats));
    }

    // MAT_DIELECTRIC
    const f32 eta = rec.front_face ? (1.f / mat->ior) : mat->ior;
    const f32 cos_theta = fminf(v3_dot(v3_neg(r.dir), rec.shading_normal), 1.f);
    const f32 sin_theta = sqrtf(fmaxf(0.f, 1.f - cos_theta * cos_theta));

    const bool cannot_refract = (eta * sin_theta) > 1.f;
    const f32 kr = cannot_refract ? 1.f : schlick_fresnel(cos_theta, mat->ior);

    const Vec3 refl_dir = v3_reflect(r.dir, rec.shading_normal);
    const Ray refl_ray = ray(v3_add(rec.p, v3_scale(rec.geom_normal, 1e-4f)), refl_dir);

    if (cannot_refract)
        return v3_mul(mat->albedo, trace_ray(sc, refl_ray, depth - 1, rng, stats));

    const Vec3 refr_dir = v3_refract(r.dir, rec.shading_normal, eta, cos_theta);
    const Ray refr_ray = ray(v3_sub(rec.p, v3_scale(rec.geom_normal, 1e-4f)), refr_dir);

    // Split reflection & refraction on early bounces for crisp glass; Russian roulette deeper down
    if (depth > sc->max_depth - 6) {
        const Vec3 c_refl = trace_ray(sc, refl_ray, depth - 1, rng, stats);
        const Vec3 c_refr = trace_ray(sc, refr_ray, depth - 1, rng, stats);
        const Vec3 combined = v3_add(v3_scale(c_refl, kr), v3_scale(c_refr, 1.f - kr));
        return v3_mul(mat->albedo, combined);
    } else {
        if (rng_f32(rng) < kr)
            return v3_mul(mat->albedo, trace_ray(sc, refl_ray, depth - 1, rng, stats));
        else
            return v3_mul(mat->albedo, trace_ray(sc, refr_ray, depth - 1, rng, stats));
    }
}
