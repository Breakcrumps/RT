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
    f32 fuzz; // Metal roughness [0, 1]
    f32 ior; // Refraction
    f32 shininess; // Blinn-Phong exponent for diffuse/glossy highlights
    f32 ks; // Blinn-Phong specular weight [0, 1]
} Material;

typedef enum {
    LIGHT_DIRECTIONAL,
    LIGHT_POINT
} LightType;

typedef struct light {
    LightType type;
    union {
        Vec3 pos, dir;
    };
    Vec3 color;
    f32 intensity;
    f32 radius; // > 0 enables soft shadow multi-sampling
} Light;

typedef struct scene {
    s32 width, height;
    s32 spp;
    s32 max_depth;
    s32 shadow_samples;
    SampleMode sample_mode;

    Camera camera;
    Vec3 bg_bottom;
    Vec3 bg_top;

    Material *materials;
    s32 mat_count, mat_cap;

    Light *lights;
    s32 light_count, light_cap;

    Sphere *spheres;
    s32 sphere_count, sphere_cap;

    Quad *quads;
    s32 quad_count, quad_cap;

    Triangle *tris;
    s32 tri_count, tri_cap;

    Box *boxes;
    s32 box_count, box_cap;

    Triangle *mesh_tris;
    u32 mesh_tri_count, mesh_tri_cap;

    BVH mesh_bvh;
    s32 mesh_mat_id;

    CausticMap caustics;
} Scene;

typedef struct scene_params {
    s32 width, height;
    s32 spp;
    s32 max_depth;
    s32 shadow_samples;
    SampleMode sample_mode;
    Vec3 cam_from, cam_at, cam_up;
    f32 cam_fov;
    Vec3 bg_bottom, bg_top;
} SceneParams;

static inline ALWAYS_INLINE SceneParams scene_params(
    s32 width, s32 height,
    s32 spp,
    s32 max_depth,
    s32 shadow_samples,
    SampleMode sample_mode,
    Vec3 cam_from, Vec3 cam_at, Vec3 cam_up,
    f32 cam_fov,
    Vec3 bg_bottom, Vec3 bg_top
)
{
    return (SceneParams){
        .width = width, .height = height,
        .spp = spp,
        .max_depth = max_depth,
        .shadow_samples = shadow_samples,
        .sample_mode = sample_mode,
        .cam_from = cam_from, .cam_at = cam_at, .cam_up = cam_up,
        .cam_fov = cam_fov,
        .bg_bottom = bg_bottom, .bg_top = bg_top
    };
}
static inline ALWAYS_INLINE SceneParams scene_params_default()
{
    return scene_params(
        800, 600, 16, 8, 4, SAMPLE_HAMMERSLEY,
        v3(0.f, 2.f, 5.f), v3(0.f, .5f, 0.f),
        v3(0.f, 1.f, 0.f),45.f,
        v3(1.f, 1.f, 1.f), v3(.45f, .68f, 1.f)
    );
}

static inline ALWAYS_INLINE Scene scene(SceneParams params)
{
    return (Scene){
        .width = params.width, .height = params.height,
        .spp = params.spp,
        .max_depth = params.max_depth,
        .shadow_samples = params.shadow_samples,
        .sample_mode = params.sample_mode,

        .bg_bottom = params.bg_bottom,
        .bg_top = params.bg_top,

        .camera = camera(
            params.cam_from, params.cam_at, params.cam_up,
            params.cam_fov, (f32)params.width / params.height
        ),

        .mesh_mat_id = -1, .caustics.target_quad_idx = -1
    };
}

static inline ALWAYS_INLINE Scene scene_default()
{
    return scene(scene_params_default());
}

static inline ALWAYS_INLINE void scene_update_cam(Scene *scene, s32 width, s32 height)
{
    scene->width = width;
    scene->height = height;

    const f32 aspect = (f32)width / height;
    const f32 half_w = aspect * v3_len(scene->camera.vertical) * .5f;

    scene->camera.horizontal = v3_scale(scene->camera.u, 2.f * half_w);
    scene->camera.lower_left = v3_sub(
        v3_sub(
            v3_sub(scene->camera.origin, v3_scale(scene->camera.horizontal, .5f)),
            v3_scale(scene->camera.vertical, .5f)
        ),
        scene->camera.w
    );
}

void scene_free(Scene *sc);
bool scene_load_config(Scene *sc, const char *path);

s32 scene_add_material(Scene *sc, Material m);
s32 scene_add_light(Scene *sc, Light l);
void scene_add_sphere(Scene *sc, Sphere s);
void scene_add_quad(Scene *sc, Quad q);
void scene_add_triangle(Scene *sc, Triangle t);
void scene_add_mesh_triangle(Scene *sc, Triangle t);
void scene_add_box(Scene *sc, Box b);

bool scene_hit(const Scene *sc, struct ray r, f32 t_min, f32 t_max, struct hit_record *rec, struct ray_stats *stats);
Vec3 scene_shadow_tint(const Scene *sc, struct ray r, f32 t_min, f32 t_max, struct ray_stats *stats);

static inline ALWAYS_INLINE void scene_build_bvh(Scene *sc)
{
    bvh_build(&sc->mesh_bvh, sc->mesh_tris, sc->mesh_tri_count);
}

#endif
