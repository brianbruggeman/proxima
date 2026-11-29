// make_qkx2_quants oracle for proxima-numeric's range_fit tests: prints one `("case", scale_bits, min_bits, [codes])` row per case.
// The fit below is ggml-quants.c:799-878 of llama.cpp f1ea2062 verbatim (GGML_RESTRICT empty). Including
// ggml-quants.c itself and calling its static fit builds an all-fused loop whose sums differ from the shipped
// libggml-base in the last bit on q4k_sub0/3/5/6 and `positive`: the library vectorizes the products it
// accumulates (proxima-numeric/src/fused.rs `accumulate`), and this copy compiled -O3 -ffp-contract=on does
// the same (its q4_K transcript on the granite and gaussian blocks matched the library's, see range_fit.rs).
// Build with quantize_oracle.sh.
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define GGML_RESTRICT

static inline int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i; memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

static float make_qkx2_quants(int n, int nmax, const float * GGML_RESTRICT x, const float * GGML_RESTRICT weights,
        uint8_t * GGML_RESTRICT L, float * GGML_RESTRICT the_min, uint8_t * GGML_RESTRICT Laux,
        float rmin, float rdelta, int nstep, bool use_mad) {
    float min = x[0];
    float max = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
#ifdef HAVE_BUGGY_APPLE_LINKER
    // use 'volatile' to prevent unroll and work around a bug in Apple ld64 1015.7
    for (volatile int i = 1; i < n; ++i) {
#else
    for (int i = 1; i < n; ++i) {
#endif
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = nmax/(max - min);
    float scale = 1/iscale;
    float best_error = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale*(x[i] - min));
        L[i] = MAX(0, MIN(nmax, l));
        float diff = scale * L[i] + min - x[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        float w = weights[i];
        best_error += w * diff;
    }
    if (nstep < 1) {
        *the_min = -min;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta*is + nmax)/(max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale*(x[i] - min));
            l = MAX(0, MIN(nmax, l));
            Laux[i] = l;
            float w = weights[i];
            sum_l += w*l;
            sum_l2 += w*l*l;
            sum_xl += w*l*x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l)/D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl)/D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff * diff;
                float w = weights[i];
                cur_error += w * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) {
                    L[i] = Laux[i];
                }
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

static void ramp(int start, float *block) {
    for (int lane = 0; lane < 32; ++lane) block[lane] = (float)(((start + lane) * 37) % 256 - 90) / 32.0f;
}

static void weights_of(const float *x, int squared_mean_plus_abs, int use_abs, float *w) {
    float sum = 0;
    for (int i = 0; i < 32; ++i) sum += x[i] * x[i];
    float root = sqrtf(sum / 32);
    for (int i = 0; i < 32; ++i) w[i] = squared_mean_plus_abs ? root + fabsf(x[i]) : use_abs ? fabsf(x[i]) : 1.0f;
}

static void row(const char *name, const float *x, int nmax, int mean_plus_abs, int use_abs, float rmin, float rdelta, int nstep, int mad) {
    float w[32], mn = 0;
    uint8_t codes[32], aux[32];
    weights_of(x, mean_plus_abs, use_abs, w);
    float scale = make_qkx2_quants(32, nmax, x, w, codes, &mn, aux, rmin, rdelta, nstep, mad);
    uint32_t sb, mb;
    memcpy(&sb, &scale, 4);
    memcpy(&mb, &mn, 4);
    printf("(\"%s\", 0x%08x, 0x%08x, [", name, sb, mb);
    for (int i = 0; i < 32; ++i) printf(i ? ",%d" : "%d", codes[i]);
    printf("]),\n");
}

int main(void) {
    float block[32];
    char name[16];
    for (int sub = 0; sub < 8; ++sub) {
        ramp(32 * sub, block);
        snprintf(name, sizeof name, "q4k_sub%d", sub);
        row(name, block, 15, 1, 0, -1.0f, 0.1f, 20, 0);
    }
    for (int lane = 0; lane < 32; ++lane) block[lane] = (float)((lane * 11) % 32 + 3) / 16.0f;
    row("positive", block, 15, 1, 0, -1.0f, 0.1f, 20, 0);
    for (int lane = 0; lane < 32; ++lane) block[lane] = 0.5f;
    row("constant", block, 15, 1, 0, -1.0f, 0.1f, 20, 0);
    ramp(64, block);
    row("q2k_abs_mad", block, 3, 0, 1, -0.5f, 0.1f, 15, 1);
    ramp(96, block);
    row("q5k_uniform", block, 31, 0, 0, -0.5f, 0.1f, 15, 0);
    ramp(128, block);
    row("plain_nstep0", block, 15, 1, 0, -1.0f, 0.1f, 0, 0);
    return 0;
}
