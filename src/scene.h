#ifndef SCENE_H
#define SCENE_H

#include "caustics.h"
#include "macros.h"
#include "vec.h"
#include "camera.h"
#include "primitives.h"
#include "bvh.h"

struct ray;
struct ray_stats;
struct hit_record;

typedef enum {
    MAT_DIFFUSE,
    MAT_METAL,
    MAT_DIELECTRIC
} MaterialType;

typedef struct material {
    MaterialType type;
    Vec3 albedo;
    float fuzz; // Metal roughness [0, 1]
    float ior; // Dielectric index of refraction (e.g., 1.5 for glass)
    float shininess; // Blinn-Phong exponent for diffuse/glossy highlights
    float ks; // Blinn-Phong specular weight [0, 1]
} Material;

typedef enum {
    LIGHT_DIRECTIONAL,
    LIGHT_POINT
} LightType;

typedef struct light {
    LightType type;
    Vec3 pos_or_dir; // Position for POINT, direction TO light (normalized) for DIRECTIONAL
    Vec3 color;
    float intensity;
    float radius; // > 0 enables soft shadow multi-sampling
} Light;

typedef struct scene {
    int width, height;
    int spp;
    int max_depth;
    int shadow_samples;
    SampleMode sample_mode;

    Camera camera;
    Vec3 bg_bottom;
    Vec3 bg_top;

    Material *materials;
    int mat_count, mat_cap;

    Light *lights;
    int light_count, light_cap;

    Sphere *spheres;
    int sphere_count, sphere_cap;

    Quad *quads;
    int quad_count, quad_cap;

    Triangle *tris;
    int tri_count, tri_cap;

    Box *boxes;
    int box_count, box_cap;

    Triangle *mesh_tris;
    u32 mesh_tri_count, mesh_tri_cap;
    BVH mesh_bvh;
    int mesh_mat_id;

    CausticMap caustics;
} Scene;

typedef struct scene_params {
    int width, height;
    int spp;
    int max_depth;
    int shadow_samples;
    SampleMode sample_mode;
    Vec3 cam_from, cam_at, cam_up;
    float cam_fov;
    Vec3 bg_bottom, bg_top;
} SceneParams;

void scene_init(Scene *sc);
void scene_fill(Scene *sc, const SceneParams *d);
static inline void scene_fill_defaults(Scene *sc)
{
    SceneParams params = {
        .width = 800, .height = 600,
        .spp = 16, .max_depth = 8,
        .shadow_samples = 4, .sample_mode = SAMPLE_HAMMERSLEY,
        .bg_bottom = v3(1.f, 1.f, 1.f), .bg_top = v3(.45f, .68f, 1.f),
        .cam_from = v3(0.f, 2.f, 5.f),
        .cam_at = v3(0.f, .5f, 0.f),
        .cam_up = v3(0.f, 1.f, 0.f),
        .cam_fov = 45.f
    };
    scene_fill(sc, &params);
}
void scene_free(Scene *sc);
bool scene_load_config(Scene *sc, const char *path);

int scene_add_material(Scene *sc, Material m);
int scene_add_light(Scene *sc, Light l);
void scene_add_sphere(Scene *sc, Sphere s);
void scene_add_quad(Scene *sc, Quad q);
void scene_add_triangle(Scene *sc, Triangle t);
void scene_add_mesh_triangle(Scene *sc, Triangle t);
void scene_add_box(Scene *sc, Box b);

bool scene_hit(const Scene *sc, struct ray r, float t_min, float t_max, struct hit_record *rec, struct ray_stats *stats);
bool scene_hit_any(const Scene *sc, struct ray r, float t_min, float t_max, struct ray_stats *stats);

static inline ALWAYS_INLINE void scene_build_bvh(Scene *sc)
{
    bvh_build(&sc->mesh_bvh, sc->mesh_tris, sc->mesh_tri_count);
}

#endif
