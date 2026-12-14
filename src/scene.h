#ifndef SCENE_H
#define SCENE_H

#include "vec.h"
#include "camera.h"
#include "primitives.h"

struct ray;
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
} Scene;

void scene_init(Scene *sc);
void scene_free(Scene *sc);
bool scene_load_config(Scene *sc, const char *path);

int scene_add_material(Scene *sc, Material m);
int scene_add_light(Scene *sc, Light l);
void scene_add_sphere(Scene *sc, Sphere s);
void scene_add_quad(Scene *sc, Quad q);
void scene_add_triangle(Scene *sc, Triangle t);
void scene_add_box(Scene *sc, Box b);

bool scene_hit(const Scene *sc, struct ray r, float t_min, float t_max, struct hit_record *rec);
bool scene_hit_any(const Scene *sc, struct ray r, float t_min, float t_max);

#endif
