#include "scene.h"
#include "bvh.h"
#include "camera.h"
#include "caustics.h"
#include "obj_loader.h"
#include "ray.h"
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

void scene_init(Scene *sc)
{
    memset(sc, 0, sizeof(*sc));
    sc->mesh_mat_id = -1;
    sc->caustics.target_quad_idx = -1;
}

void scene_fill(Scene *sc, const SceneParams *p)
{
    if (!p)
        return;
    sc->width = p->width > 0 ? p->width : 800;
    sc->height = p->height > 0 ? p->height : 600;
    sc->spp = p->spp > 0 ? p->spp : 16;
    sc->max_depth = p->max_depth > 0 ? p->max_depth : 8;
    sc->shadow_samples = p->shadow_samples > 0 ? p->shadow_samples : 4;
    sc->sample_mode = p->sample_mode;

    bool has_bg = v3_len_sq(p->bg_bottom) > 0.f || v3_len_sq(p->bg_top) > 0.f;
    sc->bg_bottom = has_bg ? p->bg_bottom : v3(1.f, 1.f, 1.f);
    sc->bg_top = has_bg ? p->bg_top : v3(.45f, .68f, 1.f);

    sc->camera = camera(
        p->cam_from, p->cam_at, p->cam_up,
        p->cam_fov, (float)sc->width / sc->height
    );
}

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
        l.pos_or_dir = v3_norm(l.pos_or_dir);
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
bool scene_hit_any(const Scene *sc, Ray r, float t_min, float t_max, RayStats *stats)
{
    HitRecord temp = {0};
    for (int i = 0; i < sc->sphere_count; i++) {
        if (hit_sphere(&sc->spheres[i], r, t_min, t_max, &temp))
            return true;
    }
    for (int i = 0; i < sc->quad_count; i++) {
        if (hit_quad(&sc->quads[i], r, t_min, t_max, &temp))
            return true;
    }
    for (int i = 0; i < sc->tri_count; i++) {
        if (hit_triangle(&sc->tris[i], r, t_min, t_max, &temp))
            return true;
    }
    for (int i = 0; i < sc->box_count; i++) {
        if (hit_box(&sc->boxes[i], r, t_min, t_max, &temp))
            return true;
    }
    if (
        sc->mesh_bvh.node_count > 0 && sc->mesh_mat_id >= 0
        && bvh_hit_any(&sc->mesh_bvh, r, t_min, t_max, stats)
    )
        return true;

    return false;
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

    scene_init(sc);
    scene_fill_defaults(sc);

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
            sscanf_s(p + 3, "%d", &sc->spp);
        } else if (!strcmp(key, "depth")) {
            sscanf_s(p + 5, "%d", &sc->max_depth);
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
                &l.pos_or_dir.x, &l.pos_or_dir.y, &l.pos_or_dir.z,
                &l.color.r, &l.color.g, &l.color.b, &l.intensity
            );
            scene_add_light(sc, l);
        } else if (!strcmp(key, "light_point")) {
            Light l = { .type = LIGHT_POINT };
            sscanf_s(
                p + 11, "%f%f%f%f%f%f%f%f",
                &l.pos_or_dir.x, &l.pos_or_dir.y, &l.pos_or_dir.z,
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
            )
            {
                if (scene_load_obj_mesh(sc, obj_path, pos, scale, mat_id, smooth != 0))
                    sc->mesh_mat_id = mat_id;
            }
        } else if (!strcmp(key, "caustics")) {
            int quad_idx = 0, res = 512;
            if (sscanf_s(p + 8, "%d%d%u%d", &quad_idx, &res, &caustic_photons, &caustic_blur) >= 2)
            {
                caustics_free(&sc->caustics);
                caustics_init(&sc->caustics, res, res, quad_idx);
            }
        }
    }

    fclose(f);
    if (sc->mesh_tri_count > 0)
        bvh_build(&sc->mesh_bvh, sc->mesh_tris, sc->mesh_tri_count);
    if (sc->caustics.data)
        caustics_build(&sc->caustics, sc, caustic_photons, caustic_blur);
    sc->camera = camera(
        cam_from, cam_at, cam_up, 
        cam_fov, (float)sc->width / sc->height
    );
    return true;
}
