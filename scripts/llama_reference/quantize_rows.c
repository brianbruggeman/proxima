// usage: quantize_rows <out_dir>
// ports proxima-model-interop/src/gguf_numeric_parity.rs's two row generators (xorshift64, closed form),
// writes each row as f32 little-endian, then llama.cpp's own ggml_quantize_chunk output (no imatrix) per type.
// stdout: one `file<TAB>type<TAB>row<TAB>elements<TAB>bytes` line per file; the .sh appends sha256.
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"

#define ROW_ELEMENTS 512

static uint64_t next_state(uint64_t *state) {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    return *state;
}

static float unit(uint64_t *state) {
    return (float)(next_state(state) >> 40) / (float)(1ULL << 24);
}

static void gaussian_with_outliers(float *row) {
    uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (int index = 0; index < ROW_ELEMENTS; ++index) {
        float sum = 0.0f;
        for (int draw = 0; draw < 12; ++draw) sum += unit(&state);
        float gaussian = sum - 6.0f;
        row[index] = index % 64 == 5 ? gaussian * 24.0f : gaussian * 0.05f;
    }
}

static void zeros_negatives_one_outlier(float *row) {
    for (int index = 0; index < ROW_ELEMENTS; ++index) row[index] = 0.0f;
    for (int index = ROW_ELEMENTS / 2; index < ROW_ELEMENTS; ++index) row[index] = -0.01f * ((float)(index % 31) + 1.0f);
    row[ROW_ELEMENTS - 7] = 1.0e4f;
}

static const enum ggml_type TYPES[] = {
    GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
    GGML_TYPE_Q1_0, GGML_TYPE_Q2_0,
};

static void write_file(const char *dir, const char *file, const void *data, size_t bytes) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, file);
    FILE *out = fopen(path, "wb");
    if (!out || fwrite(data, 1, bytes, out) != bytes) { fprintf(stderr, "write failed: %s\n", path); exit(1); }
    fclose(out);
}

static void emit_row(const char *dir, const char *row_name, const float *row) {
    char file[256];
    snprintf(file, sizeof file, "%s.f32", row_name);
    write_file(dir, file, row, ROW_ELEMENTS * sizeof(float));
    printf("%s\t%s\t%s\t%d\t%zu\n", file, "f32", row_name, ROW_ELEMENTS, ROW_ELEMENTS * sizeof(float));
    for (size_t slot = 0; slot < sizeof TYPES / sizeof TYPES[0]; ++slot) {
        enum ggml_type type = TYPES[slot];
        if (ggml_quantize_requires_imatrix(type)) { fprintf(stderr, "%s needs an imatrix\n", ggml_type_name(type)); exit(1); }
        size_t bytes = ggml_row_size(type, ROW_ELEMENTS);
        void *packed = calloc(1, bytes);
        if (ggml_quantize_chunk(type, row, packed, 0, 1, ROW_ELEMENTS, NULL) != bytes) {
            fprintf(stderr, "chunk size mismatch for %s\n", ggml_type_name(type));
            exit(1);
        }
        char name[64];
        snprintf(name, sizeof name, "%s", ggml_type_name(type));
        for (char *cursor = name; *cursor; ++cursor) *cursor = (char)tolower((unsigned char)*cursor);
        snprintf(file, sizeof file, "%s-%s.bin", name, row_name);
        write_file(dir, file, packed, bytes);
        printf("%s\t%s\t%s\t%d\t%zu\n", file, name, row_name, ROW_ELEMENTS, bytes);
        free(packed);
    }
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s out_dir\n", argv[0]); return 2; }
    float row[ROW_ELEMENTS];
    gaussian_with_outliers(row);
    emit_row(argv[1], "gaussian_with_outliers", row);
    zeros_negatives_one_outlier(row);
    emit_row(argv[1], "zeros_negatives_one_outlier", row);
    return 0;
}
