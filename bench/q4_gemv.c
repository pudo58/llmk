/* q4_gemv.c - Đo GEMV ma trận Q4 nhân vector trên CPU x86-64.
 *
 * So các cách nhân với băng thông đọc RAM của chính máy:
 *   read      : chỉ đọc toàn bộ trọng số (trần băng thông)
 *   ref       : scalar, cộng dồn double, dùng làm chuẩn so kết quả
 *   avx2_f32  : giải lượng tử Q4 ra FP32 rồi FMA (cách trong bản thiết kế)
 *   avx2_q8   : x lượng tử Q8, nhân số nguyên bằng maddubs (AVX2 thuần)
 *   vnni_q8   : x lượng tử Q8, nhân số nguyên bằng AVX-VNNI vpdpbusd
 *   vnni_q8x4 : như trên, xử lý 4 hàng một lượt để dùng lại x
 *
 * Khối Q4: 32 trọng số, scale FP16, phần tử j ở 4 bit thấp, j+16 ở 4 bit cao,
 * lưu q+8 trong 0..15. Trọng số thật = d * (nibble - 8).
 *
 * Build (GCC/Clang, Windows w64devkit hoặc Linux):
 *   gcc -O2 -o q4_gemv q4_gemv.c            (Linux thêm -pthread)
 * Chạy:
 *   q4_gemv [rows=262144] [cols=2048] [threads=số CPU logic] [reps=7]
 * Nếu CPU có AVX-VNNI nhưng CPUID bị hypervisor che, đặt Q4_FORCE_VNNI=1.
 * Đặt sai trên CPU không có AVX-VNNI thì chương trình sẽ dừng vì lệnh không hợp lệ.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cpuid.h>
#include <immintrin.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#endif

#define QK 32
#define MAXT 256
#define TGT_AVX2 __attribute__((target("avx2,fma,f16c")))
#define TGT_VNNI __attribute__((target("avx2,fma,f16c,avxvnni")))

typedef struct { uint16_t d; uint8_t qs[QK / 2]; } blk_q4;
typedef struct { float d, ds; int8_t qs[QK]; } blk_q8; /* ds = d * tổng qs */
_Static_assert(sizeof(blk_q4) == 18, "blk_q4 phải dài 18 byte");

typedef void (*kern_fn)(const blk_q4 *W, int nb, const float *xf, const blk_q8 *xq,
                        float *y, int r0, int r1);

static float f16_lut[65536];

static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1F, man = h & 0x3FF, bits;
    if (exp == 0) {
        float f = ldexpf((float)man, -24);
        return sign ? -f : f;
    }
    bits = exp == 31 ? sign | 0x7F800000u | (man << 13) : sign | ((exp + 112) << 23) | (man << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/* Chỉ dùng cho giá trị trong miền chuẩn của FP16, làm tròn về số chẵn gần nhất. */
static uint16_t fp32_to_fp16(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    uint32_t sign = (b >> 16) & 0x8000, man = b & 0x7FFFFF;
    int32_t exp = (int32_t)((b >> 23) & 0xFF) - 127 + 15;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    uint32_t h = sign | ((uint32_t)exp << 10) | (man >> 13), rem = man & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
    return (uint16_t)h;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rng(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 0x2545F4914F6CDD1Dull;
}
static float rngf(void) { return (float)(rng() >> 40) / (float)(1 << 24); }

static void quantize_q8(const float *x, blk_q8 *q, int nb) {
    for (int b = 0; b < nb; b++) {
        float amax = 0.f;
        for (int j = 0; j < QK; j++) amax = fmaxf(amax, fabsf(x[b * QK + j]));
        float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        int sum = 0;
        for (int j = 0; j < QK; j++) {
            int v = (int)lrintf(x[b * QK + j] * id);
            q[b].qs[j] = (int8_t)v;
            sum += v;
        }
        q[b].d = d;
        q[b].ds = d * (float)sum;
    }
}

/* ---------------- Kernel ---------------- */

static void k_ref(const blk_q4 *W, int nb, const float *xf, const blk_q8 *xq, float *y, int r0, int r1) {
    (void)xq;
    for (int r = r0; r < r1; r++) {
        const blk_q4 *w = W + (size_t)r * nb;
        double acc = 0;
        for (int b = 0; b < nb; b++) {
            const float *xb = xf + b * QK;
            double s = 0;
            for (int j = 0; j < QK / 2; j++) {
                s += ((w[b].qs[j] & 15) - 8) * (double)xb[j];
                s += ((w[b].qs[j] >> 4) - 8) * (double)xb[j + 16];
            }
            acc += f16_lut[w[b].d] * s;
        }
        y[r] = (float)acc;
    }
}

TGT_AVX2 static inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* 32 nibble không dấu 0..15, thứ tự phần tử 0..31. */
TGT_AVX2 static inline __m256i unpack_q4(const uint8_t *qs) {
    __m128i q = _mm_loadu_si128((const __m128i *)qs);
    return _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), _mm256_set1_epi8(0x0F));
}

TGT_AVX2 static void k_read(const blk_q4 *W, int nb, const float *xf, const blk_q8 *xq, float *y, int r0, int r1) {
    (void)xf; (void)xq;
    const char *p = (const char *)(W + (size_t)r0 * nb);
    size_t n = (size_t)(r1 - r0) * nb * sizeof(blk_q4), i = 0;
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    for (; i + 128 <= n; i += 128) {
        a0 = _mm256_add_epi64(a0, _mm256_loadu_si256((const __m256i *)(p + i)));
        a1 = _mm256_add_epi64(a1, _mm256_loadu_si256((const __m256i *)(p + i + 32)));
        a2 = _mm256_add_epi64(a2, _mm256_loadu_si256((const __m256i *)(p + i + 64)));
        a3 = _mm256_add_epi64(a3, _mm256_loadu_si256((const __m256i *)(p + i + 96)));
    }
    uint64_t t[4], s = 0;
    _mm256_storeu_si256((__m256i *)t, _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3)));
    for (; i < n; i++) s += (uint8_t)p[i];
    if (r1 > r0) y[r0] = (float)(t[0] + t[1] + t[2] + t[3] + s);
}

TGT_AVX2 static void k_avx2_f32(const blk_q4 *W, int nb, const float *xf, const blk_q8 *xq, float *y, int r0, int r1) {
    (void)xq;
    const __m256i off = _mm256_set1_epi8(8);
    for (int r = r0; r < r1; r++) {
        const blk_q4 *w = W + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            __m256i v = _mm256_sub_epi8(unpack_q4(w[b].qs), off);
            __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
            const float *xb = xf + b * QK;
            __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xb));
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(xb + 8), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xb + 16), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(xb + 24), s);
            acc = _mm256_fmadd_ps(s, _mm256_set1_ps(_cvtsh_ss(w[b].d)), acc);
        }
        y[r] = hsum256(acc);
    }
}

/* Σ(q-8)·x = Σq·x - 8·Σx; phần 8·Σx lấy từ ds đã tính sẵn. */
TGT_AVX2 static void k_avx2_q8(const blk_q4 *W, int nb, const float *xf, const blk_q8 *xq, float *y, int r0, int r1) {
    (void)xf;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; r++) {
        const blk_q4 *w = W + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        float corr = 0.f;
        for (int b = 0; b < nb; b++) {
            __m256i s = _mm256_loadu_si256((const __m256i *)xq[b].qs);
            __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4(w[b].qs), s), ones);
            float d = _cvtsh_ss(w[b].d);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * xq[b].d), acc);
            corr += d * xq[b].ds;
        }
        y[r] = hsum256(acc) - 8.f * corr;
    }
}

TGT_VNNI static void k_vnni_q8(const blk_q4 *W, int nb, const float *xf, const blk_q8 *xq, float *y, int r0, int r1) {
    (void)xf;
    for (int r = r0; r < r1; r++) {
        const blk_q4 *w = W + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        float corr = 0.f;
        for (int b = 0; b < nb; b++) {
            __m256i s = _mm256_loadu_si256((const __m256i *)xq[b].qs);
            __m256i p = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), unpack_q4(w[b].qs), s);
            float d = _cvtsh_ss(w[b].d);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * xq[b].d), acc);
            corr += d * xq[b].ds;
        }
        y[r] = hsum256(acc) - 8.f * corr;
    }
}

TGT_VNNI static void k_vnni_q8x4(const blk_q4 *W, int nb, const float *xf, const blk_q8 *xq, float *y, int r0, int r1) {
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const blk_q4 *w0 = W + (size_t)r * nb, *w1 = w0 + nb, *w2 = w1 + nb, *w3 = w2 + nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        for (int b = 0; b < nb; b++) {
            __m256i s = _mm256_loadu_si256((const __m256i *)xq[b].qs);
            float dx = xq[b].d, ds = xq[b].ds;
#define ROW(i)                                                                              \
    {                                                                                       \
        __m256i p = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), unpack_q4(w##i[b].qs), s); \
        float d = _cvtsh_ss(w##i[b].d);                                                     \
        a##i = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * dx), a##i);        \
        c##i += d * ds;                                                                     \
    }
            ROW(0) ROW(1) ROW(2) ROW(3)
#undef ROW
        }
        y[r] = hsum256(a0) - 8.f * c0;
        y[r + 1] = hsum256(a1) - 8.f * c1;
        y[r + 2] = hsum256(a2) - 8.f * c2;
        y[r + 3] = hsum256(a3) - 8.f * c3;
    }
    if (r < r1) k_vnni_q8(W, nb, xf, xq, y, r, r1);
}

/* ---------------- Luồng và thời gian ---------------- */

typedef struct {
    kern_fn fn;
    const blk_q4 *W;
    int nb;
    const float *xf;
    const blk_q8 *xq;
    float *y;
    int r0, r1;
} task_t;

static void run_task(task_t *t) { t->fn(t->W, t->nb, t->xf, t->xq, t->y, t->r0, t->r1); }

#ifdef _WIN32
static DWORD WINAPI thread_main(LPVOID p) { run_task((task_t *)p); return 0; }
static double now_sec(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
static int cpu_count(void) { SYSTEM_INFO si; GetSystemInfo(&si); return (int)si.dwNumberOfProcessors; }
static void *alloc_big(size_t n) { return _aligned_malloc(n, 64); }
static void free_big(void *p) { _aligned_free(p); }
#else
static void *thread_main(void *p) { run_task((task_t *)p); return NULL; }
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cpu_count(void) { return (int)sysconf(_SC_NPROCESSORS_ONLN); }
static void *alloc_big(size_t n) { return aligned_alloc(64, (n + 63) & ~(size_t)63); }
static void free_big(void *p) { free(p); }
#endif

static void run_parallel(kern_fn fn, const blk_q4 *W, int nb, const float *xf, const blk_q8 *xq,
                         float *y, int M, int T) {
    task_t tasks[MAXT];
    int chunk = (((M + T - 1) / T) + 3) & ~3;
    for (int i = 0; i < T; i++) {
        int r0 = i * chunk < M ? i * chunk : M;
        int r1 = r0 + chunk < M ? r0 + chunk : M;
        tasks[i] = (task_t){fn, W, nb, xf, xq, y, r0, r1};
    }
#ifdef _WIN32
    HANDLE h[MAXT];
    for (int i = 1; i < T; i++) h[i] = CreateThread(NULL, 0, thread_main, &tasks[i], 0, NULL);
    run_task(&tasks[0]);
    for (int i = 1; i < T; i++) { WaitForSingleObject(h[i], INFINITE); CloseHandle(h[i]); }
#else
    pthread_t h[MAXT];
    for (int i = 1; i < T; i++) pthread_create(&h[i], NULL, thread_main, &tasks[i]);
    run_task(&tasks[0]);
    for (int i = 1; i < T; i++) pthread_join(h[i], NULL);
#endif
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int has_avx_vnni(void) {
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 1, &a, &b, &c, &d)) return 0;
    return (a >> 4) & 1;
}

/* ---------------- main ---------------- */

int main(int argc, char **argv) {
    int M = argc > 1 ? atoi(argv[1]) : 262144;
    int K = argc > 2 ? atoi(argv[2]) : 2048;
    int T = argc > 3 ? atoi(argv[3]) : cpu_count();
    int reps = argc > 4 ? atoi(argv[4]) : 7;
    if (M < 4 || K < QK || K % QK || T < 1 || T > MAXT || reps < 1) {
        fprintf(stderr, "Dùng: q4_gemv [rows>=4] [cols chia hết cho 32] [threads 1..%d] [reps>=1]\n", MAXT);
        return 1;
    }
    __builtin_cpu_init();
    int ok_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    /* Hypervisor (ví dụ VBS của Windows) có thể che cờ CPUID dù CPU vẫn chạy được lệnh. */
    const char *force = getenv("Q4_FORCE_VNNI");
    int ok_vnni = ok_avx2 && (has_avx_vnni() || (force && *force == '1'));

    int nb = K / QK;
    size_t wbytes = (size_t)M * nb * sizeof(blk_q4);
    printf("Ma trận %d x %d Q4 = %.1f MiB | threads tối đa %d | reps %d | AVX2 %s | AVX-VNNI %s\n", M, K,
           wbytes / 1048576.0, T, reps, ok_avx2 ? "có" : "không", ok_vnni ? "có" : "không");
    if (wbytes < (size_t)256 << 20)
        printf("Cảnh báo: ma trận < 256 MiB có thể nằm một phần trong cache CPU, số đo sẽ cao hơn thực tế.\n");

    for (uint32_t i = 0; i < 65536; i++) f16_lut[i] = fp16_to_fp32((uint16_t)i);

    blk_q4 *W = alloc_big(wbytes);
    float *xf = alloc_big((size_t)K * sizeof(float));
    blk_q8 *xq = alloc_big((size_t)nb * sizeof(blk_q8));
    float *yref = alloc_big((size_t)M * sizeof(float)), *y = alloc_big((size_t)M * sizeof(float));
    if (!W || !xf || !xq || !yref || !y) {
        fprintf(stderr, "Không cấp phát được bộ nhớ.\n");
        return 1;
    }
    for (size_t i = 0; i < (size_t)M * nb; i++) {
        W[i].d = fp32_to_fp16(0.005f + 0.015f * rngf());
        uint64_t a = rng(), b = rng();
        memcpy(W[i].qs, &a, 8);
        memcpy(W[i].qs + 8, &b, 8);
    }
    for (int i = 0; i < K; i++) xf[i] = rngf() + rngf() + rngf() + rngf() - 2.f;
    quantize_q8(xf, xq, nb);

    run_parallel(k_ref, W, nb, xf, xq, yref, M, T);
    double rms = 0;
    for (int i = 0; i < M; i++) rms += (double)yref[i] * yref[i];
    rms = sqrt(rms / M);

    struct { const char *name; kern_fn fn; int ok, check; } ks[] = {
        {"read", k_read, ok_avx2, 0},
        {"ref", k_ref, 1, 1},
        {"avx2_f32", k_avx2_f32, ok_avx2, 1},
        {"avx2_q8", k_avx2_q8, ok_avx2, 1},
        {"vnni_q8", k_vnni_q8, ok_vnni, 1},
        {"vnni_q8x4", k_vnni_q8x4, ok_vnni, 1},
    };
    int nk = (int)(sizeof ks / sizeof ks[0]);
    int tlist[2] = {1, T}, nt = T > 1 ? 2 : 1;
    double best_read = 0, best_kernel = 0;
    const char *best_name = "";
    double *times = malloc(sizeof(double) * reps);

    printf("\n%-10s %7s %10s %9s %8s %12s\n", "kernel", "threads", "ms", "GB/s", "%read", "sai số/rms");
    for (int ti = 0; ti < nt; ti++) {
        int t = tlist[ti];
        double read_gbs = 0;
        for (int k = 0; k < nk; k++) {
            if (!ks[k].ok) {
                printf("%-10s %7d %10s\n", ks[k].name, t, "bỏ qua (CPU không hỗ trợ)");
                continue;
            }
            run_parallel(ks[k].fn, W, nb, xf, xq, y, M, t);
            for (int r = 0; r < reps; r++) {
                double t0 = now_sec();
                run_parallel(ks[k].fn, W, nb, xf, xq, y, M, t);
                times[r] = now_sec() - t0;
            }
            qsort(times, reps, sizeof(double), cmp_double);
            double med = times[reps / 2], gbs = wbytes / med / 1e9;
            if (k == 0) read_gbs = gbs;
            if (k == 0 && gbs > best_read) best_read = gbs;
            if (k > 0 && gbs > best_kernel) { best_kernel = gbs; best_name = ks[k].name; }
            char err[32] = "-";
            if (ks[k].check) {
                double maxd = 0;
                for (int i = 0; i < M; i++) maxd = fmax(maxd, fabs((double)y[i] - yref[i]));
                snprintf(err, sizeof err, "%.2e", rms > 0 ? maxd / rms : maxd);
            }
            char pct[16] = "-";
            if (read_gbs > 0) snprintf(pct, sizeof pct, "%.0f%%", 100.0 * gbs / read_gbs);
            printf("%-10s %7d %10.2f %9.2f %8s %12s\n", ks[k].name, t, med * 1e3, gbs, pct, err);
        }
        printf("\n");
    }

    /* Byte trọng số đọc mỗi token của Qwen3-30B-A3B khi mọi thứ đã nằm trong RAM.
     * Expert: 48 lớp x 8 x 3 x 2048 x 768 tham số. Attention: 48 x (q 2048x4096 + k,v 2048x512 + o 4096x2048).
     * LM head: 151936 x 2048. Bỏ qua norm, router và KV. */
    double expert = 48.0 * 8 * 3 * 2048 * 768, attn = 48.0 * (2048.0 * 4096 * 2 + 2048.0 * 512 * 2),
           head = 151936.0 * 2048, q4 = 18.0 / 32, q8 = 34.0 / 32;
    struct { const char *name; double bytes; } cfg[] = {
        {"expert Q4, attention + LM head BF16 (bản thiết kế)", expert * q4 + (attn + head) * 2},
        {"expert Q4, attention + LM head Q8", expert * q4 + (attn + head) * q8},
        {"tất cả Q4", (expert + attn + head) * q4},
    };
    printf("Trần decode ước tính cho Qwen3-30B-A3B nằm hết trong RAM (không tính SSD, attention theo context):\n");
    for (int i = 0; i < 3; i++)
        printf("  %-52s %5.2f GB/token -> read %.1f tok/s, %s %.1f tok/s\n", cfg[i].name, cfg[i].bytes / 1e9,
               best_read * 1e9 / cfg[i].bytes, best_name, best_kernel * 1e9 / cfg[i].bytes);

    free(times);
    free_big(W); free_big(xf); free_big(xq); free_big(yref); free_big(y);
    return 0;
}
