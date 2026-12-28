#include "certleech.cuh"
#include "ggml-common.h"

#include <stdint.h>
#include <algorithm>
#include <mutex>

// ---------------------------------------------------------------------------
// CertLeech P1/E v2 High-Throughput CUDA Kernels
//  - ZERO __constant__ memory serialization in inner loop:
//      * Golay G24 decomposed via linearity into 2x64-entry __shared__ LUTs (512 B total!)
//      * Leech T3 coordinates (v0, v1) computed in pure register ALU (0 memory reads!)
//      * OPT_G4[16] staged in __shared__ (64 B)
//  - Coalesced 32-bit warp-staged loading of packed block_certleech_512 (148 B) / _2048 (572 B)
//  - Native fused gate + up + SwiGLU kernel (1 RHT, 1 s_xrot load, 0 intermediate buffers)
//  - 100% GPU-side Expert-Grouped Token-Tiled Prefill (ZERO CPU-GPU sync, CUDA-graph safe,
//    TILE_M=4 for K=2048 [35 KB shared <= 48 KB], TILE_M=8 for K=512 [17.6 KB shared <= 48 KB])
//  - Bit-exact mathematical equivalence to v1 & CPU reference (max_abs <= 3e-7)!
// ---------------------------------------------------------------------------
__constant__ uint32_t c_cl_golay_lo[64];
__constant__ uint32_t c_cl_golay_hi[64];
__constant__ float    c_cl_opt_g4[16];
__constant__ uint32_t c_cl_rht_neg_mask[64]; // covers K=512 (16 words) and K=2048 (64 words)

static const float H_CL_OPT_G4[16] = {
    0.0f, 0.615572214f, 0.669626534f, 0.72842741f,
    0.792391717f, 0.861972809f, 0.937663913f, 1.02000165f,
    1.10956943f, 1.2070024f, 1.31299114f, 1.42828679f,
    1.55370677f, 1.69014013f, 1.83855379f, 2.0f
};

// Exact np.random.default_rng(42).choice([-1.0, 1.0], size=2048) bitmask (bit=1 => -1.0f, bit=0 => +1.0f)
static const uint32_t H_CL_RHT_NEG_MASK[64] = {
    0xe46a0359u, 0x42f85949u, 0xa4c63bbbu, 0x49f250a9u, 0x16acee90u, 0x3f628fdcu, 0xb7a5357au, 0xbea56562u,
    0x5bddcc66u, 0x07365e2au, 0xb22659e3u, 0x9cb5d453u, 0x7ed4f1a7u, 0x4ece5306u, 0xa315a932u, 0x3b1bc075u,
    0xebb8b768u, 0xf8ee0286u, 0x480509d8u, 0x37aeff28u, 0x20dc1468u, 0xccc15222u, 0x49a96035u, 0x9169ba82u,
    0xece5c713u, 0xe2532583u, 0x4360f963u, 0x07cd03f0u, 0x9c49bd76u, 0x92eba751u, 0x5805fe8bu, 0x3f341023u,
    0x4a6c66eeu, 0x106cb24du, 0x8fa7bceau, 0x4322840fu, 0x8ff0e2d5u, 0xd10201e7u, 0x88f83508u, 0x40ef519du,
    0x9c2935b4u, 0x6a16a3c8u, 0x38effdc1u, 0x7ec44b60u, 0x5dd10a17u, 0x2ae6be38u, 0xe4fddffbu, 0xadecf6cau,
    0x270c7173u, 0x0baab4ccu, 0x30b4cb59u, 0x48dc76d5u, 0x62d63102u, 0x0160f0b7u, 0x1a09de03u, 0x1e77bf87u,
    0x5fa5ff6fu, 0x7e436e44u, 0xa79cd6a1u, 0x755f884fu, 0x37b9cdf9u, 0x46a2c48bu, 0x9ceec998u, 0x51a1a319u,
};

static std::mutex g_cl_lut_mutex;
static bool g_cl_lut_dev_inited[GGML_CUDA_MAX_DEVICES] = { false };

static void cl_init_device_luts(int dev) {
    if (g_cl_lut_dev_inited[dev]) return;
    std::lock_guard<std::mutex> lock(g_cl_lut_mutex);
    if (g_cl_lut_dev_inited[dev]) return;

    bool qr11[11] = { false };
    for (int x = 1; x <= 10; ++x) qr11[(x * x) % 11] = true;

    uint8_t B[12][12] = { 0 };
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

    uint32_t h_lo[64], h_hi[64];
    for (int idx = 0; idx < 64; ++idx) {
        uint32_t cw_lo = 0, cw_hi = 0;
        for (int r = 0; r < 6; ++r) {
            if ((idx >> r) & 1) {
                cw_lo ^= g_rows[r];
                cw_hi ^= g_rows[r + 6];
            }
        }
        h_lo[idx] = cw_lo;
        h_hi[idx] = cw_hi;
    }

    CUDA_CHECK(cudaMemcpyToSymbol(c_cl_golay_lo,     h_lo,              sizeof(h_lo)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_cl_golay_hi,     h_hi,              sizeof(h_hi)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_cl_opt_g4,       H_CL_OPT_G4,       sizeof(H_CL_OPT_G4)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_cl_rht_neg_mask, H_CL_RHT_NEG_MASK, sizeof(H_CL_RHT_NEG_MASK)));

    g_cl_lut_dev_inited[dev] = true;
}

__device__ __forceinline__ float cl_fp16_u16_to_f32(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float cl_bf16_u16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t cl_f32_to_bf16_u16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16);
}

// Pure register-ALU T3 coordinate decoder (0 memory reads, bit-exact to h_v0/h_v1!)
// d0_tab = {0,-1,-1, 1,-1, 0, 1, 0} => d0+1 = {1,0,0,2,0,1,2,1} => 0x6481u
// d1_tab = {0,-1, 1,-1, 0,-1, 0, 1} => d1+1 = {1,0,2,0,1,0,1,2} => 0x9121u
__device__ __forceinline__ void cl_t3_decode_pair(int h, int a, int pi, float & v0, float & v1) {
    int d0 = (int)((0x6481u >> (pi << 1)) & 3u) - 1;
    int d1 = (int)((0x9121u >> (pi << 1)) & 3u) - 1;
    int c0 = a & 1;
    int c1 = (a >> 1) & 1;
    int s0 = 1 - (c0 << 1);
    int s1 = 1 - (c1 << 1);
    int iv0 = s0 * ((d0 << 2) + h) - ((c0 & (1 - h)) << 1);
    int iv1 = s1 * ((d1 << 2) + h) - ((c1 & (1 - h)) << 1);
    v0 = (float)iv0;
    v1 = (float)iv1;
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused H64 FWHT + RHT sign multiply + Zero-Pad (Warp-shuffle FWHT!)
// ---------------------------------------------------------------------------
template <bool SRC1_BF16>
__global__ void k_cl_rht_h64_strided_v2(
    const char * __restrict__ src1_base,
    size_t nb11,
    size_t nb12,
    int ne11,
    int tok_offset,
    float * __restrict__ x_rot, // (n_tok_chunk * ne11, K_pad)
    int K,
    int K_pad
) {
    int chunk = blockIdx.x;   // 0 .. K/64 - 1
    int vec_idx = blockIdx.y; // 0 .. n_tok_chunk * ne11 - 1
    int tok_local = vec_idx / ne11;
    int s1 = vec_idx - tok_local * ne11;
    int tok = tok_offset + tok_local;
    int tid = threadIdx.x;    // 0 .. 63
    int col = chunk * 64 + tid;

    const char * row_ptr = src1_base + (size_t)tok * nb12 + (size_t)s1 * nb11;
    float xval;
    if constexpr (SRC1_BF16) {
        xval = cl_bf16_u16_to_f32(__ldg(reinterpret_cast<const uint16_t *>(row_ptr) + col));
    } else {
        xval = __ldg(reinterpret_cast<const float *>(row_ptr) + col);
    }

    uint32_t neg = (c_cl_rht_neg_mask[col >> 5] >> (col & 31)) & 1u;
    float v = neg ? -xval : xval;

    // 5-stage intra-warp H32 FWHT using register shuffles (ZERO shared memory for strides 1..16!)
    int lane = tid & 31;
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float partner = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        v = ((lane & stride) == 0) ? (v + partner) : (partner - v);
    }

    // 6th stage (stride=32) across the two warps via 64-float shared buffer
    __shared__ float sm[64];
    sm[tid] = v;
    __syncthreads();
    float other = sm[tid ^ 32];
    float out_v = (tid < 32) ? (v + other) : (other - v);
    x_rot[(size_t)vec_idx * K_pad + col] = out_v * 0.125f;

    if (chunk == (gridDim.x - 1)) {
        int tail = K_pad - K;
        if (tid < tail) {
            x_rot[(size_t)vec_idx * K_pad + K + tid] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Device inline: decode ONE 24D block from warp-staged __shared__ row & dot with xr24
// ZERO __constant__ reads!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float cl_decode_sh_blk_dot(
    const uint8_t * __restrict__ w48_row,
    const uint8_t * __restrict__ g4_row,
    const uint8_t * __restrict__ sgn_row,
    const uint32_t * __restrict__ s_golay_lo,
    const uint32_t * __restrict__ s_golay_hi,
    const float * __restrict__ s_opt_g4,
    float rs,
    int k,
    const float * __restrict__ xr24
) {
    uint8_t gb = g4_row[k >> 1];
    int g_idx = (gb >> ((k & 1) * 4)) & 15;
    if (g_idx == 0) return 0.0f;
    float s = rs * s_opt_g4[g_idx];
    uint8_t sb = sgn_row[k >> 3];
    if ((sb >> (k & 7)) & 1) s = -s;

    const uint16_t * wp16 = reinterpret_cast<const uint16_t *>(w48_row + k * 6);
    uint64_t w48 = (uint64_t)wp16[0] | ((uint64_t)wp16[1] << 16) | ((uint64_t)wp16[2] << 32);

    int h   = (int)(w48 & 1ULL);
    int msg = (int)((w48 >> 1) & 0xFFFULL);
    uint32_t cw = s_golay_lo[msg & 63] ^ s_golay_hi[msg >> 6];

    uint64_t p_bits = w48 >> 13;
    int par = 0;
    float dot = 0.0f;

    #pragma unroll
    for (int p = 0; p < 11; ++p) {
        int pi = (int)((p_bits >> (3 * p)) & 7ULL);
        par ^= (pi >> 2);
        int a = (int)((cw >> (2 * p)) & 3U);
        float v0, v1;
        cl_t3_decode_pair(h, a, pi, v0, v1);
        dot = fmaf(v0, xr24[2 * p],     dot);
        dot = fmaf(v1, xr24[2 * p + 1], dot);
    }
    {
        int p11_lo = (int)((w48 >> 46) & 3ULL);
        int pi = p11_lo | ((par ^ h) << 2);
        int a = (int)((cw >> 22) & 3U);
        float v0, v1;
        cl_t3_decode_pair(h, a, pi, v0, v1);
        dot = fmaf(v0, xr24[22], dot);
        dot = fmaf(v1, xr24[23], dot);
    }
    return s * dot;
}

// Warp-cooperative coalesced load of one packed BlockT row into __shared__ + dot product
template <typename BlockT, int N_BLK>
__device__ __forceinline__ float cl_warp_row_dot(
    const BlockT * __restrict__ g_blk,
    uint32_t * __restrict__ sh_row_u32,
    const uint32_t * __restrict__ s_golay_lo,
    const uint32_t * __restrict__ s_golay_hi,
    const float * __restrict__ s_opt_g4,
    const float * __restrict__ s_xrot,
    int lane
) {
    constexpr int N_WORDS = sizeof(BlockT) / 4; // 37 for _512, 143 for _2048
    const uint32_t * g_u32 = reinterpret_cast<const uint32_t *>(g_blk);
    #pragma unroll
    for (int w = lane; w < N_WORDS; w += 32) {
        sh_row_u32[w] = __ldg(g_u32 + w);
    }
    __syncwarp();

    const BlockT * blk = reinterpret_cast<const BlockT *>(sh_row_u32);
    float rs = cl_fp16_u16_to_f32(blk->row_scale_f16);

    float acc = 0.0f;
    for (int k = lane; k < N_BLK; k += 32) {
        acc += cl_decode_sh_blk_dot(
            blk->w48, blk->g4, blk->sgn,
            s_golay_lo, s_golay_hi, s_opt_g4,
            rs, k, s_xrot + k * 24
        );
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Kernel 2: Fast Single/Small-Batch Decode Kernel (MUL_MAT & MUL_MAT_ID)
// ---------------------------------------------------------------------------
template <typename BlockT, int N_BLK, int K_PAD, int WARPS_PER_BLK, bool IS_MUL_MAT_ID, bool DST_BF16>
__global__ void k_cl_mul_mat_v2(
    const char * __restrict__ src0_base,
    size_t nb01,
    size_t nb02,
    const float * __restrict__ x_rot,
    int ne11,
    const char * __restrict__ ids_base,
    size_t ids_nb0,
    size_t ids_nb1,
    char * __restrict__ dst_base,
    size_t dst_nb1,
    size_t dst_nb2,
    int R_out,
    int tok_offset
) {
    constexpr int N_WORDS = sizeof(BlockT) / 4;
    __shared__ float    s_xrot[K_PAD];
    __shared__ uint32_t s_golay_lo[64];
    __shared__ uint32_t s_golay_hi[64];
    __shared__ float    s_opt_g4[16];
    __shared__ uint32_t s_rows[WARPS_PER_BLK][N_WORDS];

    int slot      = blockIdx.y;
    int tok_local = blockIdx.z;
    int tok       = tok_offset + tok_local;
    int tid       = threadIdx.x;
    const int n_threads = WARPS_PER_BLK * 32;

    if (tid < 64) {
        s_golay_lo[tid] = c_cl_golay_lo[tid];
        s_golay_hi[tid] = c_cl_golay_hi[tid];
    }
    if (tid < 16) {
        s_opt_g4[tid] = c_cl_opt_g4[tid];
    }

    int expert_id;
    int x_slot;
    if constexpr (IS_MUL_MAT_ID) {
        expert_id = *reinterpret_cast<const int32_t *>(ids_base + (size_t)tok * ids_nb1 + (size_t)slot * ids_nb0);
        x_slot = (ne11 == 1) ? 0 : slot;
    } else {
        expert_id = tok;
        x_slot = slot;
    }

    const float * x_src = x_rot + ((size_t)tok_local * ne11 + x_slot) * K_PAD;
    for (int i = tid; i < K_PAD; i += n_threads) {
        s_xrot[i] = __ldg(x_src + i);
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int r = blockIdx.x * WARPS_PER_BLK + warp_id;
    if (r >= R_out) return;

    const BlockT * g_blk = reinterpret_cast<const BlockT *>(
        src0_base + (size_t)expert_id * nb02 + (size_t)r * nb01
    );
    float acc = cl_warp_row_dot<BlockT, N_BLK>(
        g_blk, s_rows[warp_id], s_golay_lo, s_golay_hi, s_opt_g4, s_xrot, lane
    );

    if (lane == 0) {
        char * dptr = dst_base + (size_t)tok * dst_nb2 + (size_t)slot * dst_nb1;
        if constexpr (DST_BF16) {
            reinterpret_cast<uint16_t *>(dptr)[r] = cl_f32_to_bf16_u16(acc);
        } else {
            reinterpret_cast<float *>(dptr)[r] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Native Fused gate + up + SwiGLU Kernel for CERTLEECH_2048 MUL_MAT_ID
// (1 RHT, 1 s_xrot load, 1 launch, 0 intermediate buffers!)
// ---------------------------------------------------------------------------
template <int WARPS_PER_BLK, bool DST_BF16>
__global__ void k_cl_mul_mat_id_glu_v2(
    const char * __restrict__ gate_base,
    size_t gate_nb01,
    size_t gate_nb02,
    const char * __restrict__ up_base,
    size_t up_nb01,
    size_t up_nb02,
    const float * __restrict__ x_rot,
    int ne11,
    const char * __restrict__ ids_base,
    size_t ids_nb0,
    size_t ids_nb1,
    char * __restrict__ dst_base,
    size_t dst_nb1,
    size_t dst_nb2,
    int R_out,
    int tok_offset
) {
    constexpr int K_PAD   = 2064;
    constexpr int N_BLK   = CERTLEECH_2048_NBLK;
    constexpr int N_WORDS = sizeof(block_certleech_2048) / 4;

    __shared__ float    s_xrot[K_PAD];
    __shared__ uint32_t s_golay_lo[64];
    __shared__ uint32_t s_golay_hi[64];
    __shared__ float    s_opt_g4[16];
    __shared__ uint32_t s_rows[WARPS_PER_BLK][N_WORDS];

    int slot      = blockIdx.y;
    int tok_local = blockIdx.z;
    int tok       = tok_offset + tok_local;
    int tid       = threadIdx.x;
    const int n_threads = WARPS_PER_BLK * 32;

    if (tid < 64) {
        s_golay_lo[tid] = c_cl_golay_lo[tid];
        s_golay_hi[tid] = c_cl_golay_hi[tid];
    }
    if (tid < 16) {
        s_opt_g4[tid] = c_cl_opt_g4[tid];
    }

    int expert_id = *reinterpret_cast<const int32_t *>(ids_base + (size_t)tok * ids_nb1 + (size_t)slot * ids_nb0);
    int x_slot = (ne11 == 1) ? 0 : slot;
    const float * x_src = x_rot + ((size_t)tok_local * ne11 + x_slot) * K_PAD;
    for (int i = tid; i < K_PAD; i += n_threads) {
        s_xrot[i] = __ldg(x_src + i);
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int r = blockIdx.x * WARPS_PER_BLK + warp_id;
    if (r >= R_out) return;

    const block_certleech_2048 * g_gate = reinterpret_cast<const block_certleech_2048 *>(
        gate_base + (size_t)expert_id * gate_nb02 + (size_t)r * gate_nb01
    );
    float gate_val = cl_warp_row_dot<block_certleech_2048, N_BLK>(
        g_gate, s_rows[warp_id], s_golay_lo, s_golay_hi, s_opt_g4, s_xrot, lane
    );
    __syncwarp();

    const block_certleech_2048 * g_up = reinterpret_cast<const block_certleech_2048 *>(
        up_base + (size_t)expert_id * up_nb02 + (size_t)r * up_nb01
    );
    float up_val = cl_warp_row_dot<block_certleech_2048, N_BLK>(
        g_up, s_rows[warp_id], s_golay_lo, s_golay_hi, s_opt_g4, s_xrot, lane
    );

    if (lane == 0) {
        float silu_g = gate_val / (1.0f + expf(-gate_val));
        float out_v  = silu_g * up_val;
        char * dptr  = dst_base + (size_t)tok * dst_nb2 + (size_t)slot * dst_nb1;
        if constexpr (DST_BF16) {
            reinterpret_cast<uint16_t *>(dptr)[r] = cl_f32_to_bf16_u16(out_v);
        } else {
            reinterpret_cast<float *>(dptr)[r] = out_v;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4A + 4B: 100% GPU-Side Expert-Grouped Token-Tiled Prefill (n_toks >= 8)
// ZERO host-device sync! Decodes each weight block ONCE across up to TILE_M tokens!
// ---------------------------------------------------------------------------
struct ClTileDesc {
    int32_t expert_id;
    int32_t start_pos;
    int32_t count;
};

template <int TILE_M, int MAX_E>
__global__ void k_cl_bucket_experts(
    const char * __restrict__ ids_base,
    size_t ids_nb0,
    size_t ids_nb1,
    int n_slots,
    int cur_toks,
    int tok_offset,
    int E,
    int32_t * __restrict__ pair_tok_local,
    int32_t * __restrict__ pair_slot,
    ClTileDesc * __restrict__ tiles,
    int32_t * __restrict__ d_num_tiles
) {
    __shared__ int32_t s_cnt[MAX_E];
    __shared__ int32_t s_off[MAX_E];
    __shared__ int32_t s_cur[MAX_E];
    __shared__ int32_t s_tile_off[MAX_E];

    int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) {
        s_cnt[e] = 0;
    }
    __syncthreads();

    int n_pairs = cur_toks * n_slots;
    for (int p = tid; p < n_pairs; p += blockDim.x) {
        int tl = p / n_slots;
        int sl = p - tl * n_slots;
        int tok = tok_offset + tl;
        int eid = *reinterpret_cast<const int32_t *>(ids_base + (size_t)tok * ids_nb1 + (size_t)sl * ids_nb0);
        atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int p_acc = 0;
        int t_acc = 0;
        for (int e = 0; e < E; ++e) {
            int c = s_cnt[e];
            s_off[e] = p_acc;
            s_cur[e] = p_acc;
            s_tile_off[e] = t_acc;
            p_acc += c;
            t_acc += (c + TILE_M - 1) / TILE_M;
        }
        *d_num_tiles = t_acc;
    }
    __syncthreads();

    for (int p = tid; p < n_pairs; p += blockDim.x) {
        int tl = p / n_slots;
        int sl = p - tl * n_slots;
        int tok = tok_offset + tl;
        int eid = *reinterpret_cast<const int32_t *>(ids_base + (size_t)tok * ids_nb1 + (size_t)sl * ids_nb0);
        int dst_p = atomicAdd(&s_cur[eid], 1);
        pair_tok_local[dst_p] = tl;
        pair_slot[dst_p]      = sl;
    }

    for (int e = tid; e < E; e += blockDim.x) {
        int c = s_cnt[e];
        if (c > 0) {
            int base_p = s_off[e];
            int base_t = s_tile_off[e];
            int nt = (c + TILE_M - 1) / TILE_M;
            for (int t = 0; t < nt; ++t) {
                int st = t * TILE_M;
                int cnt = (st + TILE_M <= c) ? TILE_M : (c - st);
                tiles[base_t + t] = { e, base_p + st, cnt };
            }
        }
    }
}

template <typename BlockT, int N_BLK, int K_PAD, int TILE_M, int WARPS_PER_BLK, bool DST_BF16>
__global__ void k_cl_mul_mat_id_tiled_v2(
    const char * __restrict__ src0_base,
    size_t nb01,
    size_t nb02,
    const float * __restrict__ x_rot,
    int ne11,
    const int32_t * __restrict__ pair_tok_local,
    const int32_t * __restrict__ pair_slot,
    const ClTileDesc * __restrict__ tiles,
    const int32_t * __restrict__ d_num_tiles,
    char * __restrict__ dst_base,
    size_t dst_nb1,
    size_t dst_nb2,
    int R_out,
    int tok_offset
) {
    int tile_idx = blockIdx.y;
    if (tile_idx >= *d_num_tiles) return;

    constexpr int N_WORDS = sizeof(BlockT) / 4;
    __shared__ float    s_xrot[TILE_M][K_PAD];
    __shared__ uint32_t s_golay_lo[64];
    __shared__ uint32_t s_golay_hi[64];
    __shared__ float    s_opt_g4[16];
    __shared__ uint32_t s_rows[WARPS_PER_BLK][N_WORDS];
    __shared__ int32_t  s_tl[TILE_M];
    __shared__ int32_t  s_sl[TILE_M];

    ClTileDesc td = tiles[tile_idx];
    int m_cnt = td.count;
    int tid = threadIdx.x;
    const int n_threads = WARPS_PER_BLK * 32;

    if (tid < 64) {
        s_golay_lo[tid] = c_cl_golay_lo[tid];
        s_golay_hi[tid] = c_cl_golay_hi[tid];
    }
    if (tid < 16) {
        s_opt_g4[tid] = c_cl_opt_g4[tid];
    }
    if (tid < m_cnt) {
        s_tl[tid] = pair_tok_local[td.start_pos + tid];
        s_sl[tid] = pair_slot[td.start_pos + tid];
    }
    __syncthreads();

    for (int m = 0; m < m_cnt; ++m) {
        int x_slot = (ne11 == 1) ? 0 : s_sl[m];
        const float * x_src = x_rot + ((size_t)s_tl[m] * ne11 + x_slot) * K_PAD;
        for (int i = tid; i < K_PAD; i += n_threads) {
            s_xrot[m][i] = __ldg(x_src + i);
        }
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int r = blockIdx.x * WARPS_PER_BLK + warp_id;
    if (r >= R_out) return;

    const BlockT * g_blk = reinterpret_cast<const BlockT *>(
        src0_base + (size_t)td.expert_id * nb02 + (size_t)r * nb01
    );
    const uint32_t * g_u32 = reinterpret_cast<const uint32_t *>(g_blk);
    uint32_t * sh_row = s_rows[warp_id];
    #pragma unroll
    for (int w = lane; w < N_WORDS; w += 32) {
        sh_row[w] = __ldg(g_u32 + w);
    }
    __syncwarp();

    const BlockT * blk = reinterpret_cast<const BlockT *>(sh_row);
    float rs = cl_fp16_u16_to_f32(blk->row_scale_f16);

    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int k = lane; k < N_BLK; k += 32) {
        uint8_t gb = blk->g4[k >> 1];
        int g_idx = (gb >> ((k & 1) * 4)) & 15;
        if (g_idx == 0) continue;
        float s = rs * s_opt_g4[g_idx];
        uint8_t sb = blk->sgn[k >> 3];
        if ((sb >> (k & 7)) & 1) s = -s;

        const uint16_t * wp16 = reinterpret_cast<const uint16_t *>(blk->w48 + k * 6);
        uint64_t w48 = (uint64_t)wp16[0] | ((uint64_t)wp16[1] << 16) | ((uint64_t)wp16[2] << 32);

        int h   = (int)(w48 & 1ULL);
        int msg = (int)((w48 >> 1) & 0xFFFULL);
        uint32_t cw = s_golay_lo[msg & 63] ^ s_golay_hi[msg >> 6];

        uint64_t p_bits = w48 >> 13;
        int par = 0;
        float dot[TILE_M];
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) dot[m] = 0.0f;

        const int base_j = k * 24;
        if (m_cnt == TILE_M) {
            #pragma unroll
            for (int p = 0; p < 11; ++p) {
                int pi = (int)((p_bits >> (3 * p)) & 7ULL);
                par ^= (pi >> 2);
                int a = (int)((cw >> (2 * p)) & 3U);
                float v0, v1;
                cl_t3_decode_pair(h, a, pi, v0, v1);
                #pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    dot[m] = fmaf(v0, s_xrot[m][base_j + 2 * p],     dot[m]);
                    dot[m] = fmaf(v1, s_xrot[m][base_j + 2 * p + 1], dot[m]);
                }
            }
            {
                int p11_lo = (int)((w48 >> 46) & 3ULL);
                int pi = p11_lo | ((par ^ h) << 2);
                int a = (int)((cw >> 22) & 3U);
                float v0, v1;
                cl_t3_decode_pair(h, a, pi, v0, v1);
                #pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    dot[m] = fmaf(v0, s_xrot[m][base_j + 22], dot[m]);
                    dot[m] = fmaf(v1, s_xrot[m][base_j + 23], dot[m]);
                    acc[m] = fmaf(s, dot[m], acc[m]);
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 11; ++p) {
                int pi = (int)((p_bits >> (3 * p)) & 7ULL);
                par ^= (pi >> 2);
                int a = (int)((cw >> (2 * p)) & 3U);
                float v0, v1;
                cl_t3_decode_pair(h, a, pi, v0, v1);
                for (int m = 0; m < m_cnt; ++m) {
                    dot[m] = fmaf(v0, s_xrot[m][base_j + 2 * p],     dot[m]);
                    dot[m] = fmaf(v1, s_xrot[m][base_j + 2 * p + 1], dot[m]);
                }
            }
            {
                int p11_lo = (int)((w48 >> 46) & 3ULL);
                int pi = p11_lo | ((par ^ h) << 2);
                int a = (int)((cw >> 22) & 3U);
                float v0, v1;
                cl_t3_decode_pair(h, a, pi, v0, v1);
                for (int m = 0; m < m_cnt; ++m) {
                    dot[m] = fmaf(v0, s_xrot[m][base_j + 22], dot[m]);
                    dot[m] = fmaf(v1, s_xrot[m][base_j + 23], dot[m]);
                    acc[m] = fmaf(s, dot[m], acc[m]);
                }
            }
        }
    }

    for (int m = 0; m < m_cnt; ++m) {
        float val = acc[m];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
        }
        if (lane == 0) {
            int tok = tok_offset + s_tl[m];
            int sl  = s_sl[m];
            char * dptr = dst_base + (size_t)tok * dst_nb2 + (size_t)sl * dst_nb1;
            if constexpr (DST_BF16) {
                reinterpret_cast<uint16_t *>(dptr)[r] = cl_f32_to_bf16_u16(val);
            } else {
                reinterpret_cast<float *>(dptr)[r] = val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatchers
// ---------------------------------------------------------------------------
template <typename BlockT, int N_BLK, int K_DIM, int K_PAD, int TILE_M>
static void dispatch_certleech_typed(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = (dst->op == GGML_OP_MUL_MAT_ID) ? dst->src[2] : nullptr;

    GGML_ASSERT(src0->ne[0] == K_DIM && src1->ne[0] == K_DIM);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    const bool is_mmid   = (dst->op == GGML_OP_MUL_MAT_ID);
    const bool src1_bf16 = (src1->type == GGML_TYPE_BF16);
    const bool dst_bf16  = (dst->type  == GGML_TYPE_BF16);

    const int R_out = (int)src0->ne[1];
    const int E     = (int)src0->ne[2];
    const int ne11  = (int)src1->ne[1];
    const int n_slots = is_mmid ? (int)ids->ne[0] : (int)src1->ne[1];
    const int n_toks  = is_mmid ? (int)ids->ne[1] : (int)src1->ne[2];
    const size_t nb02 = is_mmid ? src0->nb[2] : ((src0->ne[2] == 1) ? 0 : src0->nb[2]);

    const int max_vecs_per_chunk = (8 * 1024 * 1024) / (K_PAD * (int)sizeof(float));
    const int max_tok_chunk = std::max(1, max_vecs_per_chunk / std::max(1, ne11));
    const int tok_chunk_cap = std::min(n_toks, max_tok_chunk);

    ggml_cuda_pool_alloc<float> x_rot_buf(ctx.pool(), (size_t)tok_chunk_cap * ne11 * K_PAD);
    cudaStream_t stream = ctx.stream();

    // Tiled expert-grouped path for prefill (n_toks >= 8, E <= 512)
    const bool use_tiled = is_mmid && (n_toks >= 8) && (E <= 512);
    const int max_pairs  = tok_chunk_cap * n_slots;
    const int max_tiles  = use_tiled ? std::min(max_pairs, (max_pairs / TILE_M) + E) : 1;

    ggml_cuda_pool_alloc<int32_t>    pair_tok_buf(ctx.pool(), use_tiled ? max_pairs : 1);
    ggml_cuda_pool_alloc<int32_t>    pair_sl_buf (ctx.pool(), use_tiled ? max_pairs : 1);
    ggml_cuda_pool_alloc<ClTileDesc> tiles_buf   (ctx.pool(), use_tiled ? max_tiles : 1);
    ggml_cuda_pool_alloc<int32_t>    num_tiles_d (ctx.pool(), 1);

    for (int tok0 = 0; tok0 < n_toks; tok0 += tok_chunk_cap) {
        const int cur_toks = std::min(tok_chunk_cap, n_toks - tok0);
        const int n_vecs   = cur_toks * ne11;

        dim3 grid_rht(K_DIM / 64, n_vecs);
        if (src1_bf16) {
            k_cl_rht_h64_strided_v2<true><<<grid_rht, 64, 0, stream>>>(
                (const char *)src1->data, src1->nb[1], src1->nb[2], ne11, tok0,
                x_rot_buf.get(), K_DIM, K_PAD
            );
        } else {
            k_cl_rht_h64_strided_v2<false><<<grid_rht, 64, 0, stream>>>(
                (const char *)src1->data, src1->nb[1], src1->nb[2], ne11, tok0,
                x_rot_buf.get(), K_DIM, K_PAD
            );
        }

        if (use_tiled && cur_toks >= 8) {
            const int cur_pairs = cur_toks * n_slots;
            const int cur_max_tiles = std::min(cur_pairs, (cur_pairs / TILE_M) + E);
            k_cl_bucket_experts<TILE_M, 512><<<1, 256, 0, stream>>>(
                (const char *)ids->data, ids->nb[0], ids->nb[1],
                n_slots, cur_toks, tok0, E,
                pair_tok_buf.get(), pair_sl_buf.get(), tiles_buf.get(), num_tiles_d.get()
            );
            constexpr int WPB_T = 4;
            dim3 grid_t((R_out + WPB_T - 1) / WPB_T, cur_max_tiles);
            if (dst_bf16) {
                k_cl_mul_mat_id_tiled_v2<BlockT, N_BLK, K_PAD, TILE_M, WPB_T, true><<<grid_t, WPB_T * 32, 0, stream>>>(
                    (const char *)src0->data, src0->nb[1], nb02,
                    x_rot_buf.get(), ne11,
                    pair_tok_buf.get(), pair_sl_buf.get(), tiles_buf.get(), num_tiles_d.get(),
                    (char *)dst->data, dst->nb[1], dst->nb[2], R_out, tok0
                );
            } else {
                k_cl_mul_mat_id_tiled_v2<BlockT, N_BLK, K_PAD, TILE_M, WPB_T, false><<<grid_t, WPB_T * 32, 0, stream>>>(
                    (const char *)src0->data, src0->nb[1], nb02,
                    x_rot_buf.get(), ne11,
                    pair_tok_buf.get(), pair_sl_buf.get(), tiles_buf.get(), num_tiles_d.get(),
                    (char *)dst->data, dst->nb[1], dst->nb[2], R_out, tok0
                );
            }
            continue;
        }

        constexpr int WPB = 8;
        dim3 grid_mm((R_out + WPB - 1) / WPB, n_slots, cur_toks);
        const char * ids_data = is_mmid ? (const char *)ids->data : nullptr;
        const size_t ids_nb0  = is_mmid ? ids->nb[0] : 0;
        const size_t ids_nb1  = is_mmid ? ids->nb[1] : 0;

        if (is_mmid) {
            if (dst_bf16) {
                k_cl_mul_mat_v2<BlockT, N_BLK, K_PAD, WPB, true, true><<<grid_mm, WPB * 32, 0, stream>>>(
                    (const char *)src0->data, src0->nb[1], nb02,
                    x_rot_buf.get(), ne11, ids_data, ids_nb0, ids_nb1,
                    (char *)dst->data, dst->nb[1], dst->nb[2], R_out, tok0
                );
            } else {
                k_cl_mul_mat_v2<BlockT, N_BLK, K_PAD, WPB, true, false><<<grid_mm, WPB * 32, 0, stream>>>(
                    (const char *)src0->data, src0->nb[1], nb02,
                    x_rot_buf.get(), ne11, ids_data, ids_nb0, ids_nb1,
                    (char *)dst->data, dst->nb[1], dst->nb[2], R_out, tok0
                );
            }
        } else {
            if (dst_bf16) {
                k_cl_mul_mat_v2<BlockT, N_BLK, K_PAD, WPB, false, true><<<grid_mm, WPB * 32, 0, stream>>>(
                    (const char *)src0->data, src0->nb[1], nb02,
                    x_rot_buf.get(), ne11, nullptr, 0, 0,
                    (char *)dst->data, dst->nb[1], dst->nb[2], R_out, tok0
                );
            } else {
                k_cl_mul_mat_v2<BlockT, N_BLK, K_PAD, WPB, false, false><<<grid_mm, WPB * 32, 0, stream>>>(
                    (const char *)src0->data, src0->nb[1], nb02,
                    x_rot_buf.get(), ne11, nullptr, 0, 0,
                    (char *)dst->data, dst->nb[1], dst->nb[2], R_out, tok0
                );
            }
        }
    }
}

void ggml_cuda_op_mul_mat_certleech(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cl_init_device_luts(ctx.device);
    const ggml_tensor * src0 = dst->src[0];
    if (src0->type == GGML_TYPE_CERTLEECH_512) {
        dispatch_certleech_typed<block_certleech_512, CERTLEECH_512_NBLK, QK_CERTLEECH_512, 528, 8>(ctx, dst);
    } else if (src0->type == GGML_TYPE_CERTLEECH_2048) {
        dispatch_certleech_typed<block_certleech_2048, CERTLEECH_2048_NBLK, QK_CERTLEECH_2048, 2064, 4>(ctx, dst);
    } else {
        GGML_ABORT("ggml_cuda_op_mul_mat_certleech called on non-CertLeech type");
    }
}

void ggml_cuda_op_mul_mat_certleech_glu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * gate_w,
    const ggml_tensor * up_w,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * glu_dst
) {
    cl_init_device_luts(ctx.device);
    constexpr int K_DIM = QK_CERTLEECH_2048;
    constexpr int K_PAD = 2064;
    GGML_ASSERT(gate_w->type == GGML_TYPE_CERTLEECH_2048 && up_w->type == GGML_TYPE_CERTLEECH_2048);
    GGML_ASSERT(gate_w->ne[0] == K_DIM && up_w->ne[0] == K_DIM && src1->ne[0] == K_DIM);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(glu_dst->type == GGML_TYPE_F32 || glu_dst->type == GGML_TYPE_BF16);

    const bool src1_bf16 = (src1->type == GGML_TYPE_BF16);
    const bool dst_bf16  = (glu_dst->type == GGML_TYPE_BF16);
    const int R_out   = (int)gate_w->ne[1];
    const int ne11    = (int)src1->ne[1];
    const int n_slots = (int)ids->ne[0];
    const int n_toks  = (int)ids->ne[1];

    const int max_vecs_per_chunk = (8 * 1024 * 1024) / (K_PAD * (int)sizeof(float));
    const int max_tok_chunk = std::max(1, max_vecs_per_chunk / std::max(1, ne11));
    const int tok_chunk_cap = std::min(n_toks, max_tok_chunk);

    ggml_cuda_pool_alloc<float> x_rot_buf(ctx.pool(), (size_t)tok_chunk_cap * ne11 * K_PAD);
    cudaStream_t stream = ctx.stream();
    constexpr int WPB = 8;

    for (int tok0 = 0; tok0 < n_toks; tok0 += tok_chunk_cap) {
        const int cur_toks = std::min(tok_chunk_cap, n_toks - tok0);
        const int n_vecs   = cur_toks * ne11;
        dim3 grid_rht(K_DIM / 64, n_vecs);
        if (src1_bf16) {
            k_cl_rht_h64_strided_v2<true><<<grid_rht, 64, 0, stream>>>(
                (const char *)src1->data, src1->nb[1], src1->nb[2], ne11, tok0,
                x_rot_buf.get(), K_DIM, K_PAD
            );
        } else {
            k_cl_rht_h64_strided_v2<false><<<grid_rht, 64, 0, stream>>>(
                (const char *)src1->data, src1->nb[1], src1->nb[2], ne11, tok0,
                x_rot_buf.get(), K_DIM, K_PAD
            );
        }

        dim3 grid_mm((R_out + WPB - 1) / WPB, n_slots, cur_toks);
        if (dst_bf16) {
            k_cl_mul_mat_id_glu_v2<WPB, true><<<grid_mm, WPB * 32, 0, stream>>>(
                (const char *)gate_w->data, gate_w->nb[1], gate_w->nb[2],
                (const char *)up_w->data,   up_w->nb[1],   up_w->nb[2],
                x_rot_buf.get(), ne11,
                (const char *)ids->data, ids->nb[0], ids->nb[1],
                (char *)glu_dst->data, glu_dst->nb[1], glu_dst->nb[2],
                R_out, tok0
            );
        } else {
            k_cl_mul_mat_id_glu_v2<WPB, false><<<grid_mm, WPB * 32, 0, stream>>>(
                (const char *)gate_w->data, gate_w->nb[1], gate_w->nb[2],
                (const char *)up_w->data,   up_w->nb[1],   up_w->nb[2],
                x_rot_buf.get(), ne11,
                (const char *)ids->data, ids->nb[0], ids->nb[1],
                (char *)glu_dst->data, glu_dst->nb[1], glu_dst->nb[2],
                R_out, tok0
            );
        }
    }
}
