// usage: dequant_fixtures <model.gguf> <out_dir>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "ggml.h"
#include "gguf.h"

#define N_VALUES 1024

static int pick_tensor(struct gguf_context * gguf, struct ggml_context * meta) {
    int64_t count = gguf_get_n_tensors(gguf);
    for (int64_t idx = 0; idx < count; idx++) {
        enum ggml_type type = gguf_get_tensor_type(gguf, idx);
        struct ggml_tensor * tensor = ggml_get_tensor(meta, gguf_get_tensor_name(gguf, idx));
        int is_float = type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
        if (is_float && ggml_n_dims(tensor) == 2 && ggml_nelements(tensor) >= N_VALUES && tensor->ne[0] >= N_VALUES) {
            return (int) idx;
        }
    }
    return -1;
}

static int load_values(const char * path, struct gguf_context * gguf, int idx, enum ggml_type type, float * out) {
    size_t elem = ggml_type_size(type);
    size_t offset = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, idx);
    unsigned char * raw = malloc(N_VALUES * elem);
    FILE * file = fopen(path, "rb");
    if (!file || fseek(file, (long) offset, SEEK_SET) != 0 || fread(raw, elem, N_VALUES, file) != N_VALUES) {
        return 1;
    }
    fclose(file);
    const struct ggml_type_traits * traits = ggml_get_type_traits(type);
    if (type == GGML_TYPE_F32) {
        memcpy(out, raw, N_VALUES * sizeof(float));
    } else {
        traits->to_float(raw, out, N_VALUES);
    }
    free(raw);
    return 0;
}

static int skip_type(int type) {
    switch (type) {
        case GGML_TYPE_F32: case GGML_TYPE_F64: case GGML_TYPE_I8: case GGML_TYPE_I16:
        case GGML_TYPE_I32: case GGML_TYPE_I64: return 1;
        default: return 0;
    }
}

static int write_fixture(const char * dir, FILE * manifest, int type, const float * src, const float * ones) {
    const struct ggml_type_traits * traits = ggml_get_type_traits((enum ggml_type) type);
    if (!traits || !traits->type_name || !traits->to_float || skip_type(type)) {
        return 0;
    }
    int use_ref = type == GGML_TYPE_Q8_1 || type == GGML_TYPE_Q8_K;
    if (use_ref && !traits->from_float_ref) {
        return 0;
    }
    int need_imatrix = ggml_quantize_requires_imatrix((enum ggml_type) type);
    size_t bytes = ggml_row_size((enum ggml_type) type, N_VALUES);
    void * packed = calloc(1, bytes);
    float * decoded = calloc(N_VALUES, sizeof(float));
    if (use_ref) {
        traits->from_float_ref(src, packed, N_VALUES);
    } else if (ggml_quantize_chunk((enum ggml_type) type, src, packed, 0, 1, N_VALUES, need_imatrix ? ones : NULL) != bytes) {
        fprintf(stderr, "quantize_chunk size mismatch for %s\n", traits->type_name);
        return -1;
    }
    traits->to_float(packed, decoded, N_VALUES);
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.bin", dir, traits->type_name);
    FILE * bin = fopen(path, "wb");
    fwrite(packed, 1, bytes, bin);
    fclose(bin);
    snprintf(path, sizeof path, "%s/%s.expected.txt", dir, traits->type_name);
    FILE * txt = fopen(path, "w");
    for (int i = 0; i < N_VALUES; i++) {
        uint32_t bits;
        memcpy(&bits, &decoded[i], 4);
        fprintf(txt, "%08x\n", bits);
    }
    fclose(txt);
    fprintf(manifest, "%s\t%d\t%d\t%zu\t%zu\t%lld\t%s\t%s\n", traits->type_name, type, N_VALUES, bytes,
            bytes / traits->type_size, (long long) traits->blck_size, need_imatrix ? "ones" : "none",
            use_ref ? "from_float_ref" : "chunk");
    free(packed);
    free(decoded);
    return 1;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s model.gguf out_dir\n", argv[0]);
        return 2;
    }
    struct ggml_context * meta = NULL;
    struct gguf_init_params params = { .no_alloc = true, .ctx = &meta };
    struct gguf_context * gguf = gguf_init_from_file(argv[1], params);
    if (!gguf) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    int idx = pick_tensor(gguf, meta);
    if (idx < 0) { fprintf(stderr, "no 2-D float tensor\n"); return 1; }
    enum ggml_type type = gguf_get_tensor_type(gguf, idx);
    printf("tensor: %s (%s)\n", gguf_get_tensor_name(gguf, idx), ggml_type_name(type));
    float src[N_VALUES], ones[N_VALUES];
    for (int i = 0; i < N_VALUES; i++) ones[i] = 1.0f;
    if (load_values(argv[1], gguf, idx, type, src)) { fprintf(stderr, "read failed\n"); return 1; }
    char path[1024];
    snprintf(path, sizeof path, "%s/manifest.tsv", argv[2]);
    FILE * manifest = fopen(path, "w");
    fprintf(manifest, "type\tid\telements\tbytes\tblocks\tblock_size\timatrix\tquantizer\n");
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        int wrote = write_fixture(argv[2], manifest, t, src, ones);
        if (wrote < 0) return 1;
        if (!wrote) {
            const struct ggml_type_traits * traits = ggml_get_type_traits((enum ggml_type) t);
            printf("skipped id %d (%s)\n", t, traits && traits->type_name ? traits->type_name : "none");
        }
    }
    fclose(manifest);
    gguf_free(gguf);
    ggml_free(meta);
    return 0;
}
