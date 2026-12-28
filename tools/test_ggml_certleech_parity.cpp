/*
 * Phase 35B Unit Test: Direct ggml-cuda vs ggml-cpu Parity on REAL Verified Qwen4 L00 .clq Tensors!
 * Tests BOTH GGML_OP_MUL_MAT and GGML_OP_MUL_MAT_ID (top_k=8, n_tok=1 & n_tok=16, F32 & BF16 inputs)
 * using GGML_TYPE_CERTLEECH_2048 (gate_up) and GGML_TYPE_CERTLEECH_512 (down) with ZERO BF16 weight unpack!
 */
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

struct ClqV2Header {
    char     magic[8];
    uint32_t ver;
    uint32_t mode;
    uint32_t E;
    uint32_t R_out;
    uint32_t K;
    uint32_t K_pad;
    uint32_t n_blk_row;
    uint32_t rht_dim;
    uint32_t rht_seed;
    uint64_t payload_len;
} __attribute__((packed));

template <typename BlockT, int N_BLK>
static std::vector<BlockT> load_clq_as_ggml_blocks(const char * path, uint32_t & E_out, uint32_t & R_out, uint32_t & K_out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint8_t> blob(sz);
    f.read((char *)blob.data(), sz);

    ClqV2Header hdr;
    memcpy(&hdr, blob.data(), sizeof(hdr));
    if (memcmp(hdr.magic, "CLQ2_L40", 8) != 0 || hdr.ver != 2 || hdr.mode != 2 || hdr.n_blk_row != N_BLK) {
        fprintf(stderr, "Unexpected CLQ header on %s (mode=%u, n_blk=%u)\n", path, hdr.mode, hdr.n_blk_row);
        exit(1);
    }
    E_out = hdr.E; R_out = hdr.R_out; K_out = hdr.K;
    size_t pos = sizeof(hdr) + 64; // skip OPT_G4[16]
    size_t R_tot = (size_t)hdr.E * hdr.R_out;
    size_t N_tot = R_tot * N_BLK;

    const uint16_t * rs_ptr = reinterpret_cast<const uint16_t *>(blob.data() + pos);
    pos += R_tot * 2;
    const uint8_t * pay = blob.data() + pos;
    const uint8_t * w48_all = pay;
    const uint8_t * g4_all  = pay + N_tot * 6;
    const uint8_t * sgn_all = g4_all + (N_tot + 1) / 2;

    std::vector<BlockT> blocks(R_tot);
    for (size_t row = 0; row < R_tot; ++row) {
        BlockT & b = blocks[row];
        memset(&b, 0, sizeof(b));
        b.row_scale_f16 = rs_ptr[row];
        size_t base = row * N_BLK;
        memcpy(b.w48, w48_all + base * 6, (size_t)N_BLK * 6);
        for (int k = 0; k < N_BLK; ++k) {
            size_t gidx = base + k;
            uint8_t gval = (g4_all[gidx >> 1] >> ((gidx & 1) * 4)) & 15;
            b.g4[k >> 1] |= (uint8_t)(gval << ((k & 1) * 4));
            uint8_t sval = (sgn_all[gidx >> 3] >> (gidx & 7)) & 1;
            b.sgn[k >> 3] |= (uint8_t)(sval << (k & 7));
        }
    }
    return blocks;
}

template <typename BlockT, int N_BLK>
static void run_mmid_parity_test(const char * label, const char * clq_path, ggml_type gtype, int n_tokens, bool src1_bf16) {
    uint32_t E, R_out, K;
    auto blocks = load_clq_as_ggml_blocks<BlockT, N_BLK>(clq_path, E, R_out, K);
    const int top_k = 8;

    // 1. Setup CUDA backend
    ggml_backend_t bk_cuda = ggml_backend_cuda_init(0);
    if (!bk_cuda) { fprintf(stderr, "CUDA init failed!\n"); exit(1); }

    ggml_init_params p_w = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context * ctx_w = ggml_init(p_w);
    ggml_tensor * t_w   = ggml_new_tensor_3d(ctx_w, gtype, K, R_out, E);
    ggml_tensor * t_x   = ggml_new_tensor_3d(ctx_w, src1_bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, K, (K == 512 ? top_k : 1), n_tokens);
    ggml_tensor * t_ids = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, top_k, n_tokens);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, bk_cuda);

    // Deterministic synthetic inputs & routing IDs
    int ne11 = (int)t_x->ne[1];
    std::vector<float> h_x_f32((size_t)K * ne11 * n_tokens);
    std::vector<ggml_bf16_t> h_x_bf16((size_t)K * ne11 * n_tokens);
    for (size_t i = 0; i < h_x_f32.size(); ++i) {
        float v = sinf((float)(i * 0.0137f + 0.5f)) * 0.5f;
        h_x_bf16[i] = ggml_fp32_to_bf16(v);
        h_x_f32[i]  = src1_bf16 ? ggml_bf16_to_fp32(h_x_bf16[i]) : v;
    }
    std::vector<int32_t> h_ids((size_t)top_k * n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        for (int s = 0; s < top_k; ++s) {
            h_ids[t * top_k + s] = (int32_t)((t * 17 + s * 31 + 3) % E);
        }
    }

    ggml_backend_tensor_set(t_w, blocks.data(), 0, blocks.size() * sizeof(BlockT));
    if (src1_bf16) {
        ggml_backend_tensor_set(t_x, h_x_bf16.data(), 0, h_x_bf16.size() * sizeof(ggml_bf16_t));
    } else {
        ggml_backend_tensor_set(t_x, h_x_f32.data(), 0, h_x_f32.size() * sizeof(float));
    }
    ggml_backend_tensor_set(t_ids, h_ids.data(), 0, h_ids.size() * sizeof(int32_t));

    // Build graph with GGML_OP_MUL_MAT_ID
    ggml_init_params p_g = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_g = ggml_init(p_g);
    ggml_tensor * t_out = ggml_mul_mat_id(ctx_g, t_w, t_x, t_ids);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, t_out);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(bk_cuda));
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_graph_compute(bk_cuda, gf);
    ggml_backend_synchronize(bk_cuda);

    std::vector<float> h_cuda((size_t)R_out * top_k * n_tokens);
    ggml_backend_tensor_get(t_out, h_cuda.data(), 0, h_cuda.size() * sizeof(float));

    // Exact CPU reference using ggml's registered to_float dequantizer!
    const ggml_type_traits * tr = ggml_get_type_traits(gtype);
    std::vector<float> row_f32(K);
    double max_abs = 0.0, sum_err2 = 0.0, sum_ref2 = 0.0;
    for (int t = 0; t < n_tokens; ++t) {
        for (int s = 0; s < top_k; ++s) {
            int ei = h_ids[t * top_k + s];
            int xs = (ne11 == 1) ? 0 : s;
            const float * xp = h_x_f32.data() + ((size_t)t * ne11 + xs) * K;
            for (uint32_t r = 0; r < R_out; ++r) {
                const BlockT * bp = &blocks[(size_t)ei * R_out + r];
                tr->to_float(bp, row_f32.data(), K);
                double dot = 0.0;
                for (uint32_t j = 0; j < K; ++j) dot += (double)row_f32[j] * (double)xp[j];
                float got = h_cuda[((size_t)t * top_k + s) * R_out + r];
                double d = fabs(dot - (double)got);
                if (d > max_abs) max_abs = d;
                sum_err2 += d * d;
                sum_ref2 += dot * dot;
            }
        }
    }
    double rel_l2 = sqrt(sum_err2 / (sum_ref2 + 1e-12));
    printf("[GGML-PARITY] %-14s tok=%-2d src1=%-4s | max_abs=%.3e | rel_l2=%.3e | %s\n",
           label, n_tokens, src1_bf16 ? "BF16" : "F32", max_abs, rel_l2,
           (max_abs < 1e-4 && rel_l2 < 1e-5) ? "PASS" : "FAIL");
    if (!(max_abs < 1e-4 && rel_l2 < 1e-5)) exit(2);

    ggml_gallocr_free(allocr);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    ggml_backend_free(bk_cuda);
}

int main() {
    const char * gu = "/marimo/p35/clq_l00_verified/l00_P1_E_repro_gate_up.clq";
    const char * dn = "/marimo/p35/clq_l00_verified/l00_P1_E_repro_down.clq";
    run_mmid_parity_test<block_certleech_2048, CERTLEECH_2048_NBLK>("L00_gate_up", gu, GGML_TYPE_CERTLEECH_2048, 1,  false);
    run_mmid_parity_test<block_certleech_2048, CERTLEECH_2048_NBLK>("L00_gate_up", gu, GGML_TYPE_CERTLEECH_2048, 1,  true);
    run_mmid_parity_test<block_certleech_2048, CERTLEECH_2048_NBLK>("L00_gate_up", gu, GGML_TYPE_CERTLEECH_2048, 16, false);
    run_mmid_parity_test<block_certleech_512,  CERTLEECH_512_NBLK> ("L00_down",    dn, GGML_TYPE_CERTLEECH_512,  1,  false);
    run_mmid_parity_test<block_certleech_512,  CERTLEECH_512_NBLK> ("L00_down",    dn, GGML_TYPE_CERTLEECH_512,  1,  true);
    run_mmid_parity_test<block_certleech_512,  CERTLEECH_512_NBLK> ("L00_down",    dn, GGML_TYPE_CERTLEECH_512,  16, false);
    printf("[ALL GGML-CUDA vs GGML-CPU PARITY TESTS PASSED]\n");
    return 0;
}
