#include "scene.h"
#include "bvh.h"
#include "camera.h"
#include "caustics.h"
#include "obj_loader.h"
#include "ray.h"
#include "vec.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#define GROW_ARRAY(ptr, count, cap, type) \
    do { \
        if ((count) >= (cap)) { \
            (cap) = (cap) < 8 ? 8 : (cap) << 1; \
            (ptr) = realloc((ptr), sizeof(type) * (size_t)(cap)); \
        } \
    } while (0)

void scene_free(Scene *sc)
{
    free(sc->materials);
    free(sc->lights);
    free(sc->spheres);
    free(sc->quads);
    free(sc->tris);
    free(sc->boxes);
    free(sc->mesh_tris);
    bvh_free(&sc->mesh_bvh);
    caustics_free(&sc->caustics);
    memset(sc, 0, sizeof(*sc));
}

int scene_add_material(Scene *sc, Material m)
{
    GROW_ARRAY(sc->materials, sc->mat_count, sc->mat_cap, Material);
    sc->materials[sc->mat_count] = m;
    return sc->mat_count++;
}

int scene_add_light(Scene *sc, Light l)
{
    if (l.type == LIGHT_DIRECTIONAL)
        l.dir = v3_norm(l.dir);
    GROW_ARRAY(sc->lights, sc->light_count, sc->light_cap, Light);
    sc->lights[sc->light_count] = l;
    return sc->light_count++;
}

void scene_add_sphere(Scene *sc, Sphere s)
{
    GROW_ARRAY(sc->spheres, sc->sphere_count, sc->sphere_cap, Sphere);
    sc->spheres[sc->sphere_count++] = s;
}

void scene_add_quad(Scene *sc, Quad q)
{
    GROW_ARRAY(sc->quads, sc->quad_count, sc->quad_cap, Quad);
    sc->quads[sc->quad_count++] = q;
}

void scene_add_triangle(Scene *sc, Triangle t)
{
    GROW_ARRAY(sc->tris, sc->tri_count, sc->tri_cap, Triangle);
    sc->tris[sc->tri_count++] = t;
}

void scene_add_mesh_triangle(Scene *sc, Triangle t)
{
    GROW_ARRAY(sc->mesh_tris, sc->mesh_tri_count, sc->mesh_tri_cap, Triangle);
    sc->mesh_tris[sc->mesh_tri_count++] = t;
}

void scene_add_box(Scene *sc, Box b)
{
    GROW_ARRAY(sc->boxes, sc->box_count, sc->box_cap, Box);
    sc->boxes[sc->box_count++] = b;
}

bool scene_hit(const Scene *sc, Ray r, float t_min, float t_max, HitRecord *rec, RayStats *stats)
{
    HitRecord temp = {0};
    bool hit_anything = false;
    float closest = t_max;

    for (int i = 0; i < sc->sphere_count; i++) {
        if (hit_sphere(&sc->spheres[i], r, t_min, closest, &temp)) {
            hit_anything = true;
            closest = temp.t;
            *rec = temp;
        }
    }
    for (int i = 0; i < sc->quad_count; i++) {
        if (hit_quad(&sc->quads[i], r, t_min, closest, &temp)) {
            hit_anything = true;
            closest = temp.t;
            *rec = temp;
            rec->is_caustic_receiver = i == sc->caustics.target_quad_idx;
        }
    }
    for (int i = 0; i < sc->tri_count; i++) {
        if (hit_triangle(&sc->tris[i], r, t_min, closest, &temp)) {
            hit_anything = true;
            closest = temp.t;
            *rec = temp;
        }
    }
    for (int i = 0; i < sc->box_count; i++) {
        if (hit_box(&sc->boxes[i], r, t_min, closest, &temp)) {
            hit_anything = true;
            closest = temp.t;
            *rec = temp;
        }
    }
    if (sc->mesh_bvh.node_count > 0) {
        if (bvh_hit(&sc->mesh_bvh, r, t_min, closest, &temp, stats)) {
            hit_anything = true;
            closest = temp.t;
            *rec = temp;
        }
    }
    return hit_anything;
}

// Early-exit shadow ray check (ignores glass/dielectrics so light passes through glass)
Vec3 scene_shadow_tint(const Scene *sc, Ray r, float t_min, float t_max, RayStats *stats)
{
    Vec3 tint = v3(1.f, 1.f, 1.f);
    HitRecord temp = {0};

    for (int i = 0; i < sc->sphere_count; i++) {
        if (hit_sphere(&sc->spheres[i], r, t_min, t_max, &temp)) {
            const Material *m = &sc->materials[sc->spheres[i].mat_id];
            if (m->type != MAT_DIELECTRIC)
                return v3(0.f, 0.f, 0.f);
            tint = v3_mul(tint, m->albedo);
        }
    }
    for (int i = 0; i < sc->quad_count; i++) {
        if (hit_quad(&sc->quads[i], r, t_min, t_max, &temp)) {
            const Material *m = &sc->materials[sc->quads[i].mat_id];
            if (m->type != MAT_DIELECTRIC)
                return v3(0.f, 0.f, 0.f);
            tint = v3_mul(tint, m->albedo);
        }
    }
    for (int i = 0; i < sc->tri_count; i++) {
        if (hit_triangle(&sc->tris[i], r, t_min, t_max, &temp)) {
            const Material *m = &sc->materials[sc->tris[i].mat_id];
            if (m->type != MAT_DIELECTRIC)
                return v3(0.f, 0.f, 0.f);
            tint = v3_mul(tint, m->albedo);
        }
    }
    for (int i = 0; i < sc->box_count; i++) {
        if (hit_box(&sc->boxes[i], r, t_min, t_max, &temp)) {
            const Material *m = &sc->materials[sc->boxes[i].mat_id];
            if (m->type != MAT_DIELECTRIC)
                return v3(0.f, 0.f, 0.f);
            tint = v3_mul(tint, m->albedo);
        }
    }
    if (
        sc->mesh_bvh.node_count > 0 && sc->mesh_mat_id >= 0
        && bvh_hit_any(&sc->mesh_bvh, r, t_min, t_max, stats)
    ) {
        const Material *m = &sc->materials[sc->mesh_mat_id];
        if (m->type != MAT_DIELECTRIC)
            return v3(0.f, 0.f, 0.f);
        tint = v3_mul(tint, m->albedo);
    }

    return tint;
}


bool scene_load_config(Scene *sc, const char *path)
{
    FILE *f;
    if (fopen_s(&f, path, "r"))
        return false;

    Vec3 cam_from = v3(0, 2, 5), cam_at = v3(0, .5f, 0), cam_up = v3(0, 1, 0);
    float cam_fov = 45.f;

    u32 caustic_photons = 400000;
    int caustic_blur = 3;

    char line[512];
    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        while (isspace(*p))
            p++;
        if (*p == '\0' || *p == '#')
            continue;

        char key[64];
        if (sscanf_s(p, "%63s", key) != 1)
            continue;

        // if (!strcmp(key, "res")) {
        //     sscanf_s(p + 3, "%d%d", &sc->width, &sc->height);
        if (!strcmp(key, "spp")) {
            sc->spp = strtol(p + 3, NULL, 10);
        } else if (!strcmp(key, "depth")) {
            sc->max_depth = strtol(p + 5, NULL, 10);
        } else if (!strcmp(key, "sampler")) {
            char mode[32];
            if (sscanf_s(p + 7, "%31s", mode) == 1) {
                if (!strcmp(mode, "regular"))
                    sc->sample_mode = SAMPLE_REGULAR;
                else if (!strcmp(mode, "random"))
                    sc->sample_mode = SAMPLE_RANDOM;
                else
                    sc->sample_mode = SAMPLE_HAMMERSLEY;
            }
        } else if (!strcmp(key, "cam")) {
            sscanf_s(
                p + 3, "%f%f%f%f%f%f%f%f%f%f",
                &cam_from.x, &cam_from.y, &cam_from.z,
                &cam_at.x, &cam_at.y, &cam_at.z,
                &cam_up.x, &cam_up.y, &cam_up.z, &cam_fov
            );
        } else if (!strcmp(key, "mat_diffuse")) {
            Material m = { .type = MAT_DIFFUSE, .shininess = 32.f, .ks = .2f };
            sscanf_s(p + 11, "%f%f%f%f%f", &m.albedo.r, &m.albedo.g, &m.albedo.b, &m.ks, &m.shininess);
            scene_add_material(sc, m);
        } else if (!strcmp(key, "mat_metal")) {
            Material m = { .type = MAT_METAL };
            sscanf_s(p + 9, "%f%f%f%f", &m.albedo.r, &m.albedo.g, &m.albedo.b, &m.fuzz);
            scene_add_material(sc, m);
        } else if (!strcmp(key, "mat_glass")) {
            Material m = { .type = MAT_DIELECTRIC, .albedo = v3(1, 1, 1), .ior = 1.5f };
            sscanf_s(p + 9, "%f%f%f%f", &m.ior, &m.albedo.r, &m.albedo.g, &m.albedo.b);
            scene_add_material(sc, m);
        } else if (!strcmp(key, "light_dir")) {
            Light l = { .type = LIGHT_DIRECTIONAL };
            sscanf_s(
                p + 9, "%f%f%f%f%f%f%f",
                &l.dir.x, &l.dir.y, &l.dir.z,
                &l.color.r, &l.color.g, &l.color.b, &l.intensity
            );
            scene_add_light(sc, l);
        } else if (!strcmp(key, "light_point")) {
            Light l = { .type = LIGHT_POINT };
            sscanf_s(
                p + 11, "%f%f%f%f%f%f%f%f",
                &l.pos.x, &l.pos.y, &l.pos.z,
                &l.color.r, &l.color.g, &l.color.b, &l.intensity, &l.radius
            );
            scene_add_light(sc, l);
        } else if (!strcmp(key, "sphere")) {
            Sphere s;
            sscanf_s(p + 6, "%f%f%f%f%d", &s.center.x, &s.center.y, &s.center.z, &s.radius, &s.mat_id);
            scene_add_sphere(sc, s);
        } else if (!strcmp(key, "quad")) {
            Vec3 q, u, v;
            int mat_id, unb = 0;
            sscanf_s(
                p + 4, "%f%f%f%f%f%f%f%f%f%d%d",
                &q.x, &q.y, &q.z, &u.x, &u.y, &u.z, &v.x, &v.y, &v.z, &mat_id, &unb
            );
            scene_add_quad(sc, quad(q, u, v, unb != 0, mat_id));
        } else if (!strcmp(key, "box")) {
            Box b;
            sscanf_s(
                p + 3, "%f%f%f%f%f%f%d",
                &b.min.x, &b.min.y, &b.min.z, &b.max.x, &b.max.y, &b.max.z, &b.mat_id
            );
            scene_add_box(sc, b);
        } else if (!strcmp(key, "tri")) {
            Triangle t = { .uv0 = {0, 0}, .uv1 = {1, 0}, .uv2 = {0.5f, 1} };
            sscanf_s(
                p + 3, "%f%f%f%f%f%f%f%f%f%d",
                &t.v0.x, &t.v0.y, &t.v0.z,
                &t.v1.x, &t.v1.y, &t.v1.z,
                &t.v2.x, &t.v2.y, &t.v2.z, &t.mat_id
            );
            scene_add_triangle(sc, t);
        } else if (!strcmp(key, "mesh")) {
            char obj_path[256];
            Vec3 pos;
            float scale;
            int mat_id, smooth = 1;
            if (sscanf_s(
                p + 4, "%255s%f%f%f%f%d%d",
                obj_path, (unsigned)sizeof(obj_path),
                &pos.x, &pos.y, &pos.z, &scale, &mat_id, &smooth) >= 6
            ) {
                if (scene_load_obj_mesh(sc, obj_path, pos, scale, mat_id, smooth != 0))
                    sc->mesh_mat_id = mat_id;
            }
        } else if (!strcmp(key, "caustics")) {
            int quad_idx = 0, res = 512;
            if (sscanf_s(p + 8, "%d%d%u%d", &quad_idx, &res, &caustic_photons, &caustic_blur) >= 2) {
                caustics_free(&sc->caustics);
                caustics_init(&sc->caustics, res, res, quad_idx);
            }
        } else if (!strcmp(key, "shadow_samples")) {
            sc->shadow_samples = strtol(p + 14, NULL, 10);
        }
    }

    fclose(f);
    if (sc->mesh_tri_count > 0) {
        bvh_build(&sc->mesh_bvh, sc->mesh_tris, sc->mesh_tri_count);
        free(sc->mesh_tris);
        sc->mesh_tris = NULL;
        sc->mesh_tri_count = sc->mesh_tri_cap = 0;
    }
    if (sc->caustics.data)
        caustics_build(&sc->caustics, sc, caustic_photons, caustic_blur);
    sc->camera = camera(
        cam_from, cam_at, cam_up, 
        cam_fov, (float)sc->width / sc->height
    );
    return true;
}
