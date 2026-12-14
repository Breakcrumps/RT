#ifndef OBJ_LOADER_H
#define OBJ_LOADER_H

struct scene;
struct vec3;

bool scene_load_obj_mesh(
    struct scene *sc, const char *filename,
    struct vec3 pos, float scale, int mat_id, bool smooth_normals
);

#endif
