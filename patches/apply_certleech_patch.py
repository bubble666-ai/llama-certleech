"""Idempotent surgical patcher adding GGML_TYPE_CERTLEECH_512 (141) and
GGML_TYPE_CERTLEECH_2048 (142) to llama.cpp commit 9c6a37dab2ee86d34a054ec69a984fc26c108d56 (b13702).
"""
import os
import shutil
import sys


def patch_once(path, marker, anchor, insertion, mode="after"):
    txt = open(path, "r", encoding="utf-8").read()
    if marker in txt:
        print(f"[PATCH SKIP] Already patched: {path}")
        return
    idx = txt.find(anchor)
    assert idx != -1, f"Anchor not found in {path}:\n{anchor}"
    if mode == "after":
        out = txt[:idx + len(anchor)] + insertion + txt[idx + len(anchor):]
    elif mode == "before":
        out = txt[:idx] + insertion + txt[idx:]
    elif mode == "replace":
        out = txt[:idx] + insertion + txt[idx + len(anchor):]
    else:
        raise ValueError(mode)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    print(f"[PATCH OK] {path}")


CPU_CERTLEECH_C = r"""
// ===========================================================================
// CertLeech P1/E CPU Reference Dequantizer & Dot Product (512 & 2048)
// ===========================================================================
static uint32_t g_cl_cpu_golay_cw[4096];
static int8_t   g_cl_cpu_t3_v0[2][4][8];
static int8_t   g_cl_cpu_t3_v1[2][4][8];
static int      g_cl_cpu_inited = 0;

static const float g_cl_cpu_opt_g4[16] = {
    0.0f, 0.615572214f, 0.669626534f, 0.72842741f,
    0.792391717f, 0.861972809f, 0.937663913f, 1.02000165f,
    1.10956943f, 1.2070024f, 1.31299114f, 1.42828679f,
    1.55370677f, 1.69014013f, 1.83855379f, 2.0f
};

static const uint32_t g_cl_cpu_rht_neg_mask[64] = {
    0xe46a0359u, 0x42f85949u, 0xa4c63bbbu, 0x49f250a9u, 0x16acee90u, 0x3f628fdcu, 0xb7a5357au, 0xbea56562u,
    0x5bddcc66u, 0x07365e2au, 0xb22659e3u, 0x9cb5d453u, 0x7ed4f1a7u, 0x4ece5306u, 0xa315a932u, 0x3b1bc075u,
    0xebb8b768u, 0xf8ee0286u, 0x480509d8u, 0x37aeff28u, 0x20dc1468u, 0xccc15222u, 0x49a96035u, 0x9169ba82u,
    0xece5c713u, 0xe2532583u, 0x4360f963u, 0x07cd03f0u, 0x9c49bd76u, 0x92eba751u, 0x5805fe8bu, 0x3f341023u,
    0x4a6c66eeu, 0x106cb24du, 0x8fa7bceau, 0x4322840fu, 0x8ff0e2d5u, 0xd10201e7u, 0x88f83508u, 0x40ef519du,
    0x9c2935b4u, 0x6a16a3c8u, 0x38effdc1u, 0x7ec44b60u, 0x5dd10a17u, 0x2ae6be38u, 0xe4fddffbu, 0xadecf6cau,
    0x270c7173u, 0x0baab4ccu, 0x30b4cb59u, 0x48dc76d5u, 0x62d63102u, 0x0160f0b7u, 0x1a09de03u, 0x1e77bf87u,
    0x5fa5ff6fu, 0x7e436e44u, 0xa79cd6a1u, 0x755f884fu, 0x37b9cdf9u, 0x46a2c48bu, 0x9ceec998u, 0x51a1a319u,
};

static void cl_cpu_init_luts(void) {
    if (g_cl_cpu_inited) return;
    int qr11[11] = {0};
    for (int x = 1; x <= 10; ++x) qr11[(x * x) % 11] = 1;
    uint8_t B[12][12];
    memset(B, 0, sizeof(B));
    for (int j = 1; j < 12; ++j) { B[0][j] = 1; B[j][0] = 1; }
    for (int i = 0; i < 11; ++i) {
        for (int j = 0; j < 11; ++j) {
            int diff = ((j - i) % 11 + 11) % 11;
            if (i == j || qr11[diff]) B[i + 1][j + 1] = 1;
        }
    }
    uint32_t g_rows[12];
    for (int r = 0; r < 12; ++r) {
        uint32_t m = (1u << r);
        for (int c = 0; c < 12; ++c) {
            if (B[r][c]) m |= (1u << (12 + c));
        }
        g_rows[r] = m;
    }
    for (int msg = 0; msg < 4096; ++msg) {
        uint32_t cw = 0;
        for (int r = 0; r < 12; ++r) {
            if ((msg >> r) & 1) cw ^= g_rows[r];
        }
        g_cl_cpu_golay_cw[msg] = cw;
    }
    const int d0_tab[8] = { 0, -1, -1,  1, -1,  0,  1,  0 };
    const int d1_tab[8] = { 0, -1,  1, -1,  0, -1,  0,  1 };
    for (int h = 0; h < 2; ++h) {
        for (int a = 0; a < 4; ++a) {
            int c0 = a & 1, c1 = (a >> 1) & 1;
            int s0 = 1 - 2 * c0, s1 = 1 - 2 * c1;
            for (int pi = 0; pi < 8; ++pi) {
                g_cl_cpu_t3_v0[h][a][pi] = (int8_t)(s0 * (4 * d0_tab[pi] + h) - 2 * c0 * (1 - h));
                g_cl_cpu_t3_v1[h][a][pi] = (int8_t)(s1 * (4 * d1_tab[pi] + h) - 2 * c1 * (1 - h));
            }
        }
    }
    g_cl_cpu_inited = 1;
}

static void cl_cpu_fwht64_inv_inplace(float * v, int K) {
    for (int base = 0; base < K; base += 64) {
        float * x = v + base;
        for (int stride = 1; stride < 64; stride <<= 1) {
            for (int i = 0; i < 64; i += (stride << 1)) {
                for (int j = 0; j < stride; ++j) {
                    float a = x[i + j];
                    float b = x[i + j + stride];
                    x[i + j]          = a + b;
                    x[i + j + stride] = a - b;
                }
            }
        }
        for (int i = 0; i < 64; ++i) {
            int col = base + i;
            float val = x[i] * 0.125f;
            uint32_t neg = (g_cl_cpu_rht_neg_mask[col >> 5] >> (col & 31)) & 1u;
            x[i] = neg ? -val : val;
        }
    }
}

static void cl_cpu_dequant_one_row(
    uint16_t row_scale_f16, const uint8_t * w48_arr, const uint8_t * g4_arr, const uint8_t * sgn_arr,
    int n_blk, int K, float * out_row
) {
    cl_cpu_init_luts();
    float rs = GGML_FP16_TO_FP32(row_scale_f16);
    float tmp[2064];
    for (int k = 0; k < n_blk; ++k) {
        uint8_t gb = g4_arr[k >> 1];
        int g_idx = (gb >> ((k & 1) * 4)) & 15;
        if (g_idx == 0) {
            for (int j = 0; j < 24; ++j) tmp[k * 24 + j] = 0.0f;
            continue;
        }
        float s = rs * g_cl_cpu_opt_g4[g_idx];
        uint8_t sb = sgn_arr[k >> 3];
        if ((sb >> (k & 7)) & 1) s = -s;

        const uint8_t * wp = w48_arr + k * 6;
        uint64_t w48 = (uint64_t)wp[0] | ((uint64_t)wp[1] << 8) | ((uint64_t)wp[2] << 16) |
                       ((uint64_t)wp[3] << 24) | ((uint64_t)wp[4] << 32) | ((uint64_t)wp[5] << 40);
        int h = (int)(w48 & 1ULL);
        int msg = (int)((w48 >> 1) & 0xFFFULL);
        uint32_t cw = g_cl_cpu_golay_cw[msg];
        uint64_t p_bits = w48 >> 13;
        int par = 0;
        for (int p = 0; p < 11; ++p) {
            int pi = (int)((p_bits >> (3 * p)) & 7ULL);
            par ^= (pi >> 2);
            int a = (int)((cw >> (2 * p)) & 3U);
            tmp[k * 24 + 2 * p]     = s * (float)g_cl_cpu_t3_v0[h][a][pi];
            tmp[k * 24 + 2 * p + 1] = s * (float)g_cl_cpu_t3_v1[h][a][pi];
        }
        {
            int p11_lo = (int)((w48 >> 46) & 3ULL);
            int pi = p11_lo | ((par ^ h) << 2);
            int a = (int)((cw >> 22) & 3U);
            tmp[k * 24 + 22] = s * (float)g_cl_cpu_t3_v0[h][a][pi];
            tmp[k * 24 + 23] = s * (float)g_cl_cpu_t3_v1[h][a][pi];
        }
    }
    memcpy(out_row, tmp, (size_t)K * sizeof(float));
    cl_cpu_fwht64_inv_inplace(out_row, K);
}

void dequantize_row_certleech_512(const block_certleech_512 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_CERTLEECH_512 == 0);
    const int64_t nb = k / QK_CERTLEECH_512;
    for (int64_t i = 0; i < nb; ++i) {
        cl_cpu_dequant_one_row(x[i].row_scale_f16, x[i].w48, x[i].g4, x[i].sgn, CERTLEECH_512_NBLK, QK_CERTLEECH_512, y + i * QK_CERTLEECH_512);
    }
}

void dequantize_row_certleech_2048(const block_certleech_2048 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_CERTLEECH_2048 == 0);
    const int64_t nb = k / QK_CERTLEECH_2048;
    for (int64_t i = 0; i < nb; ++i) {
        cl_cpu_dequant_one_row(x[i].row_scale_f16, x[i].w48, x[i].g4, x[i].sgn, CERTLEECH_2048_NBLK, QK_CERTLEECH_2048, y + i * QK_CERTLEECH_2048);
    }
}

void ggml_vec_dot_certleech_512_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by); GGML_UNUSED(nrc);
    const block_certleech_512 * x = (const block_certleech_512 *)vx;
    const float * y = (const float *)vy;
    const int nb = n / QK_CERTLEECH_512;
    float sum = 0.0f;
    float row[QK_CERTLEECH_512];
    for (int i = 0; i < nb; ++i) {
        cl_cpu_dequant_one_row(x[i].row_scale_f16, x[i].w48, x[i].g4, x[i].sgn, CERTLEECH_512_NBLK, QK_CERTLEECH_512, row);
        const float * yi = y + i * QK_CERTLEECH_512;
        for (int j = 0; j < QK_CERTLEECH_512; ++j) sum += row[j] * yi[j];
    }
    *s = sum;
}

void ggml_vec_dot_certleech_2048_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by); GGML_UNUSED(nrc);
    const block_certleech_2048 * x = (const block_certleech_2048 *)vx;
    const float * y = (const float *)vy;
    const int nb = n / QK_CERTLEECH_2048;
    float sum = 0.0f;
    float row[QK_CERTLEECH_2048];
    for (int i = 0; i < nb; ++i) {
        cl_cpu_dequant_one_row(x[i].row_scale_f16, x[i].w48, x[i].g4, x[i].sgn, CERTLEECH_2048_NBLK, QK_CERTLEECH_2048, row);
        const float * yi = y + i * QK_CERTLEECH_2048;
        for (int j = 0; j < QK_CERTLEECH_2048; ++j) sum += row[j] * yi[j];
    }
    *s = sum;
}
"""


def main():
    repo = sys.argv[1]
    patch_dir = os.path.dirname(os.path.abspath(__file__))

    # 1. ggml/include/ggml.h
    patch_once(
        os.path.join(repo, "ggml/include/ggml.h"),
        "GGML_TYPE_CERTLEECH_512",
        "        GGML_TYPE_PTQ1_0  = 143, // ternary, group 128",
        "        GGML_TYPE_CERTLEECH_512  = 141, // CertLeech P1/E 24D Leech+Golay (K=512)\n"
        "        GGML_TYPE_CERTLEECH_2048 = 142, // CertLeech P1/E 24D Leech+Golay (K=2048)\n",
        mode="before",
    )

    # 2. ggml/src/ggml-common.h
    patch_once(
        os.path.join(repo, "ggml/src/ggml-common.h"),
        "block_certleech_512",
        'static_assert(sizeof(block_ptq1_0) == sizeof(ggml_half) + QK_PTQ1_0 / 64 + (QK_PTQ1_0 - 4 * QK_PTQ1_0 / 64) / 5, "wrong ptq1_0 block size/padding");',
        """

// CertLeech P1/E packed row blocks (bit-identical to .clq v2 mode=2, seed=42)
#define QK_CERTLEECH_512    512
#define QK_CERTLEECH_2048   2048
#define CERTLEECH_512_NBLK  22
#define CERTLEECH_2048_NBLK 86

typedef struct {
    uint16_t row_scale_f16;
    uint8_t  w48[CERTLEECH_512_NBLK * 6];
    uint8_t  g4[(CERTLEECH_512_NBLK + 1) / 2];
    uint8_t  sgn[(CERTLEECH_512_NBLK + 7) / 8];
} block_certleech_512;
static_assert(sizeof(block_certleech_512) == 148, "wrong block_certleech_512 size");

typedef struct {
    uint16_t row_scale_f16;
    uint8_t  w48[CERTLEECH_2048_NBLK * 6];
    uint8_t  g4[(CERTLEECH_2048_NBLK + 1) / 2];
    uint8_t  sgn[(CERTLEECH_2048_NBLK + 7) / 8];
} block_certleech_2048;
static_assert(sizeof(block_certleech_2048) == 572, "wrong block_certleech_2048 size");
""",
        mode="after",
    )

    # 3. ggml/src/ggml-quants.h
    patch_once(
        os.path.join(repo, "ggml/src/ggml-quants.h"),
        "dequantize_row_certleech_512",
        "GGML_API void quantize_row_ptq1_0_ref(const float * GGML_RESTRICT x, block_ptq1_0 * GGML_RESTRICT y, int64_t k);",
        """
GGML_API void dequantize_row_certleech_512 (const block_certleech_512  * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API void dequantize_row_certleech_2048(const block_certleech_2048 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API void ggml_vec_dot_certleech_512_f32 (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
GGML_API void ggml_vec_dot_certleech_2048_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
""",
        mode="after",
    )

    # 4. ggml/src/ggml-quants.c (append clean C implementation at EOF)
    qc_path = os.path.join(repo, "ggml/src/ggml-quants.c")
    qc_txt = open(qc_path, "r", encoding="utf-8").read()
    if "dequantize_row_certleech_512" not in qc_txt:
        with open(qc_path, "a", encoding="utf-8") as f:
            f.write(CPU_CERTLEECH_C)
        print(f"[PATCH OK] {qc_path}")
    else:
        print(f"[PATCH SKIP] Already patched: {qc_path}")

    # 5. ggml/src/ggml.c
    patch_once(
        os.path.join(repo, "ggml/src/ggml.c"),
        "[GGML_TYPE_CERTLEECH_512]",
        "    [GGML_TYPE_PTQ1_0] = {",
        """    [GGML_TYPE_CERTLEECH_512] = {
        .type_name                = "certleech_512",
        .blck_size                = QK_CERTLEECH_512,
        .type_size                = sizeof(block_certleech_512),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_certleech_512,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_CERTLEECH_2048] = {
        .type_name                = "certleech_2048",
        .blck_size                = QK_CERTLEECH_2048,
        .type_size                = sizeof(block_certleech_2048),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_certleech_2048,
        .from_float_ref           = NULL,
    },
""",
        mode="before",
    )

    # 6. ggml/src/ggml-cpu/quants.h + ggml/src/ggml-cpu/ggml-cpu.c
    patch_once(
        os.path.join(repo, "ggml/src/ggml-cpu/quants.h"),
        "ggml_vec_dot_certleech_512_f32",
        "void ggml_vec_dot_ptq1_0_q8_0",
        "void ggml_vec_dot_certleech_512_f32 (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
        "void ggml_vec_dot_certleech_2048_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n",
        mode="before",
    )
    patch_once(
        os.path.join(repo, "ggml/src/ggml-cpu/ggml-cpu.c"),
        "[GGML_TYPE_CERTLEECH_512]",
        "    [GGML_TYPE_PTQ1_0] = {",
        """    [GGML_TYPE_CERTLEECH_512] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_certleech_512_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_CERTLEECH_2048] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_certleech_2048_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
""",
        mode="before",
    )

    # 7. ggml/src/ggml-cpu/ops.cpp (add CERTLEECH cases everywhere PTQ1_0 appears!)
    ops_path = os.path.join(repo, "ggml/src/ggml-cpu/ops.cpp")
    ops_txt = open(ops_path, "r", encoding="utf-8").read()
    if "GGML_TYPE_CERTLEECH_512" not in ops_txt:
        ops_new = ops_txt.replace(
            "case GGML_TYPE_PTQ1_0:",
            "case GGML_TYPE_CERTLEECH_512:\n        case GGML_TYPE_CERTLEECH_2048:\n        case GGML_TYPE_PTQ1_0:",
        )
        assert ops_new != ops_txt
        with open(ops_path, "w", encoding="utf-8") as f:
            f.write(ops_new)
        print(f"[PATCH OK] {ops_path}")
    else:
        print(f"[PATCH SKIP] Already patched: {ops_path}")

    # 8. ggml/src/ggml-cuda/certleech.cuh & certleech.cu
    shutil.copyfile(os.path.join(patch_dir, "certleech.cuh"), os.path.join(repo, "ggml/src/ggml-cuda/certleech.cuh"))
    shutil.copyfile(os.path.join(patch_dir, "certleech.cu"),  os.path.join(repo, "ggml/src/ggml-cuda/certleech.cu"))
    print("[PATCH OK] Copied certleech.cuh and certleech.cu into ggml/src/ggml-cuda/")

    # 9. ggml/src/ggml-cuda/mm.cu (include certleech.cuh + early dispatch in ggml_cuda_op_mul_mat!)
    mm_path = os.path.join(repo, "ggml/src/ggml-cuda/mm.cu")
    patch_once(
        mm_path,
        '#include "certleech.cuh"',
        '#include "mm.cuh"',
        '\n#include "certleech.cuh"',
        mode="after",
    )
    patch_once(
        mm_path,
        "ggml_cuda_op_mul_mat_certleech",
        "void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {",
        """
    if (dst->src[0]->type == GGML_TYPE_CERTLEECH_512 || dst->src[0]->type == GGML_TYPE_CERTLEECH_2048) {
        ggml_cuda_op_mul_mat_certleech(ctx, dst);
        return;
    }""",
        mode="after",
    )

    # 10. ggml/src/ggml-cuda/ggml-cuda.cu (supports_op: accept CERTLEECH_512 & CERTLEECH_2048!)
    cuda_path = os.path.join(repo, "ggml/src/ggml-cuda/ggml-cuda.cu")
    patch_once(
        cuda_path,
        "GGML_TYPE_CERTLEECH_512",
        "                    case GGML_TYPE_NVFP4:",
        "                    case GGML_TYPE_CERTLEECH_512:\n"
        "                    case GGML_TYPE_CERTLEECH_2048:\n",
        mode="before",
    )

    print("[ALL PATCHES APPLIED CLEANLY]")


if __name__ == "__main__":
    main()
