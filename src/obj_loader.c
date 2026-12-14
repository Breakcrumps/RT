#include "obj_loader.h"

#define TINYOBJ_LOADER_C_IMPLEMENTATION
#include "../external/tinyobj_loader_c.h"

#include "type_aliases.h"
#include "vec.h"
#include "scene.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

static void get_file_data_stdio(
    void *ctx, const char *filename, int is_mtl,
    const char *obj_filename, char **data, size_t *len
)
{
    *data = NULL;
    *len = 0;
    if (!filename) return;

    FILE *f;
    if (fopen_s(&f, filename, "rb"))
        return;

    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) {
        fclose(f);
        return;
    }

    char *buf = malloc((size_t)sz + 1);
    if (!buf) {
        fclose(f);
        return;
    }

    size_t read_bytes = fread(buf, 1, (size_t)sz, f);
    buf[read_bytes] = '\0';
    fclose(f);

    *data = buf;
    *len = read_bytes;
}

bool scene_load_obj_mesh(Scene *sc, const char *filename, Vec3 pos, float scale, int mat_id, bool smooth_normals)
{
    tinyobj_attrib_t attrib;
    tinyobj_shape_t *shapes = NULL;
    size_t num_shapes = 0;
    tinyobj_material_t *materials = NULL;
    size_t num_materials = 0;

    int ret = tinyobj_parse_obj(
        &attrib, &shapes, &num_shapes, &materials, &num_materials,
        filename, get_file_data_stdio, NULL, TINYOBJ_FLAG_TRIANGULATE
    );
    if (ret != TINYOBJ_SUCCESS) {
        fprintf(stderr, "Failed to parse OBJ: %s\n", filename);
        return false;
    }

    u32 tri_count = attrib.num_faces / 3;
    if (!tri_count) {
        tinyobj_attrib_free(&attrib);
        tinyobj_shapes_free(shapes, num_shapes);
        tinyobj_materials_free(materials, num_materials);
        return false;
    }

    Vec3 bmin = v3(FLT_MAX, FLT_MAX, FLT_MAX);
    Vec3 bmax = v3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
    for (u32 i = 0; i < attrib.num_vertices; i++) {
        Vec3 v = v3(attrib.vertices[3 * i], attrib.vertices[3 * i + 1], attrib.vertices[3 * i + 2]);
        bmin = v3_min(bmin, v);
        bmax = v3_max(bmax, v);
    }

    Vec3 center = v3(.5f * (bmin.x + bmax.x), bmin.y, .5f * (bmin.z + bmax.z)); // Опора по низу (min.y)
    Vec3 extent = v3_sub(bmax, bmin);
    float max_dim = fmaxf(extent.x, fmaxf(extent.y, extent.z));
    float norm_scale = (max_dim > 1e-8f) ? (scale / max_dim) : 1.f;

    bool file_has_normals = attrib.num_normals > 0;
    Vec3 *computed_vnorms = NULL;
    if (!file_has_normals && smooth_normals) {
        computed_vnorms = calloc(attrib.num_vertices, sizeof(Vec3));
        for (u32 t = 0; t < tri_count; t++) {
            int i0 = attrib.faces[3 * t].v_idx;
            int i1 = attrib.faces[3 * t + 1].v_idx;
            int i2 = attrib.faces[3 * t + 2].v_idx;
            Vec3 p0 = v3(attrib.vertices[3 * i0], attrib.vertices[3 * i0 + 1], attrib.vertices[3 * i0 + 2]);
            Vec3 p1 = v3(attrib.vertices[3 * i1], attrib.vertices[3 * i1 + 1], attrib.vertices[3 * i1 + 2]);
            Vec3 p2 = v3(attrib.vertices[3 * i2], attrib.vertices[3 * i2 + 1], attrib.vertices[3 * i2 + 2]);
            Vec3 fn = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));
            computed_vnorms[i0] = v3_add(computed_vnorms[i0], fn);
            computed_vnorms[i1] = v3_add(computed_vnorms[i1], fn);
            computed_vnorms[i2] = v3_add(computed_vnorms[i2], fn);
        }
        for (u32 i = 0; i < attrib.num_vertices; i++) {
            computed_vnorms[i] = v3_norm(computed_vnorms[i]);
        }
    }

    // 3. Формируем треугольники в мировых координатах
    for (u32 t = 0; t < tri_count; t++) {
        tinyobj_vertex_index_t f0 = attrib.faces[3 * t];
        tinyobj_vertex_index_t f1 = attrib.faces[3 * t + 1];
        tinyobj_vertex_index_t f2 = attrib.faces[3 * t + 2];

        Vec3 raw0 = v3(attrib.vertices[3 * f0.v_idx], attrib.vertices[3 * f0.v_idx + 1], attrib.vertices[3 * f0.v_idx + 2]);
        Vec3 raw1 = v3(attrib.vertices[3 * f1.v_idx], attrib.vertices[3 * f1.v_idx + 1], attrib.vertices[3 * f1.v_idx + 2]);
        Vec3 raw2 = v3(attrib.vertices[3 * f2.v_idx], attrib.vertices[3 * f2.v_idx + 1], attrib.vertices[3 * f2.v_idx + 2]);

        Triangle tri = { .mat_id = mat_id };
        tri.v0 = v3_add(pos, v3_scale(v3_sub(raw0, center), norm_scale));
        tri.v1 = v3_add(pos, v3_scale(v3_sub(raw1, center), norm_scale));
        tri.v2 = v3_add(pos, v3_scale(v3_sub(raw2, center), norm_scale));

        if (attrib.num_texcoords > 0 && f0.vt_idx >= 0 && f1.vt_idx >= 0 && f2.vt_idx >= 0) {
            tri.uv0 = (Vec2){ attrib.texcoords[2 * f0.vt_idx], attrib.texcoords[2 * f0.vt_idx + 1] };
            tri.uv1 = (Vec2){ attrib.texcoords[2 * f1.vt_idx], attrib.texcoords[2 * f1.vt_idx + 1] };
            tri.uv2 = (Vec2){ attrib.texcoords[2 * f2.vt_idx], attrib.texcoords[2 * f2.vt_idx + 1] };
        }

        if (file_has_normals && f0.vn_idx >= 0 && f1.vn_idx >= 0 && f2.vn_idx >= 0) {
            tri.has_vertex_normals = true;
            tri.n0 = v3_norm(v3(attrib.normals[3 * f0.vn_idx], attrib.normals[3 * f0.vn_idx + 1], attrib.normals[3 * f0.vn_idx + 2]));
            tri.n1 = v3_norm(v3(attrib.normals[3 * f1.vn_idx], attrib.normals[3 * f1.vn_idx + 1], attrib.normals[3 * f1.vn_idx + 2]));
            tri.n2 = v3_norm(v3(attrib.normals[3 * f2.vn_idx], attrib.normals[3 * f2.vn_idx + 1], attrib.normals[3 * f2.vn_idx + 2]));
        } else if (computed_vnorms) {
            tri.has_vertex_normals = true;
            tri.n0 = computed_vnorms[f0.v_idx];
            tri.n1 = computed_vnorms[f1.v_idx];
            tri.n2 = computed_vnorms[f2.v_idx];
        } else {
            tri.has_vertex_normals = false;
        }

        scene_add_mesh_triangle(sc, tri);
    }

    free(computed_vnorms);
    tinyobj_attrib_free(&attrib);
    tinyobj_shapes_free(shapes, num_shapes);
    tinyobj_materials_free(materials, num_materials);
    printf("Loaded OBJ '%s': %u triangles\n", filename, tri_count);
    return true;
}
