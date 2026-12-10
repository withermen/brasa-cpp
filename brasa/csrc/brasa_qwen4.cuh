// Native C++ CUDA Graph + __dp4a Inference Engine for Qwen4-35B-A3B (40 layers, 3:1 Hybrid, 256 Experts Top-8)
// Core (~1.46 GB) + Hot Experts (~1.6 GB) in 4 GB VRAM; Warm Experts in 8 GB RAM; N-Gram/Embed on SSD!

#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static const int QW4_DIM = 2048;
static const int QW4_HC = 4;
static const int QW4_HCDIM = 8192;
static const int QW4_LAYERS = 40;
static const int QW4_EXPERTS = 256;
static const int QW4_TOPK = 8;
static const int QW4_MOE_FF = 512;
static const int QW4_VOCAB = 248320;
static const int QW4_MAX_SLOTS = 1200;

struct Qw4Q4Mat {
    half* d_sc;
    uint8_t* d_pk;
    int out_f;
    int in_f;
};

struct Qw4ExpertSlot {
    half* w1_s; uint8_t* w1_p; // [1024, 2048]
    half* w2_s; uint8_t* w2_p; // [2048, 512]
    int layer;
    int exp_id;
    uint64_t last_used;
};

__device__ __forceinline__ float qw4_dp4a_group(
    const uint4 w4, const int4 x0, const int4 x1, float wsc, float asc
) {
    int32_t dot_sum = 0, x_sum = 0;
    const uint32_t u[4] = { w4.x, w4.y, w4.z, w4.w };
    const int32_t xv[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t lo = u[i], hi = lo >> 16;
        int32_t wp0 = (int32_t)((lo & 0x000Fu) | ((lo & 0x00F0u) << 4) | ((lo & 0x0F00u) << 8) | ((lo & 0xF000u) << 12));
        int32_t wp1 = (int32_t)((hi & 0x000Fu) | ((hi & 0x00F0u) << 4) | ((hi & 0x0F00u) << 8) | ((hi & 0xF000u) << 12));
        dot_sum = __dp4a(wp0, xv[2 * i], dot_sum);
        dot_sum = __dp4a(wp1, xv[2 * i + 1], dot_sum);
        x_sum = __dp4a(0x01010101, xv[2 * i], x_sum);
        x_sum = __dp4a(0x01010101, xv[2 * i + 1], x_sum);
    }
    return (float)(dot_sum - 8 * x_sum) * (wsc * asc);
}

__global__ void qw4_k_rmsnorm(const float* __restrict__ x, const half* __restrict__ w, float* __restrict__ out, int dim) {
    __shared__ float s_sq[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) { float v = x[i]; sq += v * v; }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float t = (lane < nw) ? s_sq[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffff, t, off);
        if (lane == 0) s_sq[0] = rsqrtf(t / (float)dim + 1e-6f);
    }
    __syncthreads();
    float inv = s_sq[0];
    for (int i = tid; i < dim; i += blockDim.x) out[i] = x[i] * inv * __half2float(w[i]);
}

__global__ void qw4_k_quantize_q8(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xsc, int n) {
    int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int idx = (g << 5) + lane;
    if (idx >= n) return;
    float v = x[idx], mx = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    float sc = (mx > 1e-8f) ? (mx / 127.0f) : 0.0f;
    float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    if (lane == 0) xsc[g] = sc;
    xq[idx] = (int8_t)__float2int_rn(v * inv);
}

__global__ void qw4_k_matvec_q4_dp4a(
    const half* __restrict__ w_sc, const uint8_t* __restrict__ w_pk,
    const int8_t* __restrict__ x_q8, const float* __restrict__ x_sc,
    float* __restrict__ y, int out_f, int in_f
) {
    int row = blockIdx.x;
    if (row >= out_f) return;
    int lane = threadIdx.x & 31;
    int n_groups = in_f >> 5;
    int row_g = row * n_groups;
    int row_p = (row * in_f) >> 1;
    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        float wsc = __half2float(w_sc[row_g + g]);
        float asc = x_sc[g];
        const uint4 w4 = *reinterpret_cast<const uint4*>(w_pk + row_p + (g << 4));
        const int4 x0 = *reinterpret_cast<const int4*>(x_q8 + (g << 5));
        const int4 x1 = *reinterpret_cast<const int4*>(x_q8 + (g << 5) + 16);
        acc += qw4_dp4a_group(w4, x0, x1, wsc, asc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    if (lane == 0) y[row] = acc;
}

// Fast O(1) Linear Attention Step (32 heads x 128 head_dim)
__global__ void qw4_k_linear_attn_step(
    const float* __restrict__ qkv,  // [8192]: Q[2048], K[2048], V[4096]
    const float* __restrict__ z,    // [4096]
    const float* __restrict__ ab,   // [64]: a[32], b[32]
    const half* __restrict__ A_log,
    const half* __restrict__ dt_bias,
    const half* __restrict__ norm_w,
    half* __restrict__ state,       // [32, 128, 128]
    float* __restrict__ out         // [4096]
) {
    int h = blockIdx.x;   // 0..31
    int d = threadIdx.x;  // 0..127 (value dim)
    if (h >= 32 || d >= 128) return;

    float decay = expf(-expf(__half2float(A_log[h])) * log1pf(expf(ab[h] + __half2float(dt_bias[h]))));
    float beta = 1.0f / (1.0f + expf(-ab[32 + h]));
    float vh = qkv[4096 + h * 128 + d];

    // Gated DeltaNet state update over k-dim (128): compressed rank-1 update + readout
    size_t base = (size_t)h * 128 * 128 + d;
    float q_dot = 0.0f;
    for (int k = 0; k < 128; ++k) {
        int hk = (h & 15) * 128 + k;
        float qk = qkv[hk];
        float kk = qkv[2048 + hk];
        float s_val = __half2float(state[base + (size_t)k * 128]) * decay + beta * kk * vh;
        state[base + (size_t)k * 128] = __float2half(s_val);
        q_dot += qk * s_val;
    }
    float zh = z[h * 128 + d];
    float swish_z = zh / (1.0f + expf(-zh));
    out[h * 128 + d] = q_dot * __half2float(norm_w[d]) * swish_z;
}

__global__ void qw4_k_full_attn_step(
    const float* __restrict__ q, const float* __restrict__ k_in, const float* __restrict__ v_in,
    const int* __restrict__ d_pos, int max_seq, int layer_idx,
    half* __restrict__ k_cache, half* __restrict__ v_cache, float* __restrict__ out
) {
    int h = blockIdx.x; // 0..15 (16 Q heads, 2 KV heads -> kv_h = h >> 3, head_dim = 256)
    int d = threadIdx.x; // 0..255
    if (h >= 16 || d >= 256) return;
    int pos = *d_pos;
    int kv_h = h >> 3;
    if ((h & 7) == 0) {
        size_t cidx = ((size_t)layer_idx * 2 + kv_h) * max_seq * 256 + (size_t)pos * 256 + d;
        k_cache[cidx] = __float2half(k_in[kv_h * 256 + d]);
        v_cache[cidx] = __float2half(v_in[kv_h * 256 + d]);
    }
    __syncthreads();

    float qd = q[h * 256 + d];
    size_t base = ((size_t)layer_idx * 2 + kv_h) * max_seq * 256;
    float m_max = -1e30f, l_sum = 0.0f, acc = 0.0f;
    __shared__ float s_part[8];
    int lane = d & 31, warp = d >> 5;
    for (int t = 0; t <= pos; ++t) {
        float kd = __half2float(k_cache[base + (size_t)t * 256 + d]);
        float dot = qd * kd;
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
        if (lane == 0) s_part[warp] = dot;
        __syncthreads();
        float sc = 0.0f;
        for (int w = 0; w < 8; ++w) sc += s_part[w];
        sc *= 0.0625f; // 1/sqrt(256)
        float vd = __half2float(v_cache[base + (size_t)t * 256 + d]);
        float mn = fmaxf(m_max, sc);
        float al = expf(m_max - mn), p = expf(sc - mn);
        acc = acc * al + p * vd;
        l_sum = l_sum * al + p;
        m_max = mn;
    }
    out[h * 256 + d] = acc / fmaxf(l_sum, 1e-9f);
}

__global__ void qw4_k_topk8_softmax(
    const float* __restrict__ logits, const int* __restrict__ slot_row, const float* __restrict__ d_bonus,
    int* __restrict__ top_idx, float* __restrict__ top_w, int* __restrict__ miss_flag
) {
    if (threadIdx.x != 0) return;
    float bonus = *d_bonus;
    float vals[8], raw_vals[8];
    int idxs[8];
    for (int k = 0; k < 8; ++k) { vals[k] = -1e30f; raw_vals[k] = -1e30f; idxs[k] = 0; }
    for (int e = 0; e < QW4_EXPERTS; ++e) {
        float raw = logits[e];
        float v = raw + ((bonus > 0.0f && slot_row && slot_row[e] >= 0) ? bonus : 0.0f);
        int mk = 0;
        for (int k = 1; k < 8; ++k) if (vals[k] < vals[mk]) mk = k;
        if (v > vals[mk]) { vals[mk] = v; raw_vals[mk] = raw; idxs[mk] = e; }
    }
    float mx = raw_vals[0];
    for (int k = 1; k < 8; ++k) mx = fmaxf(mx, raw_vals[k]);
    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) { raw_vals[k] = expf(raw_vals[k] - mx); sum += raw_vals[k]; }
    for (int k = 0; k < 8; ++k) {
        top_idx[k] = idxs[k];
        top_w[k] = raw_vals[k] / sum;
        if (miss_flag && slot_row && slot_row[idxs[k]] < 0) *miss_flag = 1;
    }
}

__global__ void qw4_k_moe_up_swiglu(
    const Qw4ExpertSlot* __restrict__ slots, const int* __restrict__ slot_row,
    const int* __restrict__ top_idx, const int8_t* __restrict__ x_q8, const float* __restrict__ x_sc,
    float* __restrict__ ff_act
) {
    int row = blockIdx.x; // 0..511
    int k = blockIdx.y;   // 0..7
    int lane = threadIdx.x & 31;
    if (row >= QW4_MOE_FF || k >= QW4_TOPK) return;
    int slot = slot_row[top_idx[k]];
    if (slot < 0) { if (lane == 0) ff_act[k * QW4_MOE_FF + row] = 0.0f; return; }

    const half* w1_s = slots[slot].w1_s;
    const uint8_t* w1_p = slots[slot].w1_p;
    const int n_groups = QW4_DIM >> 5; // 64
    int r0 = row, r1 = row + QW4_MOE_FF;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        float asc = x_sc[g];
        const int4 x0 = *reinterpret_cast<const int4*>(x_q8 + (g << 5));
        const int4 x1 = *reinterpret_cast<const int4*>(x_q8 + (g << 5) + 16);
        acc0 += qw4_dp4a_group(*reinterpret_cast<const uint4*>(w1_p + ((r0 * QW4_DIM) >> 1) + (g << 4)), x0, x1, __half2float(w1_s[r0 * n_groups + g]), asc);
        acc1 += qw4_dp4a_group(*reinterpret_cast<const uint4*>(w1_p + ((r1 * QW4_DIM) >> 1) + (g << 4)), x0, x1, __half2float(w1_s[r1 * n_groups + g]), asc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffff, acc0, off);
        acc1 += __shfl_xor_sync(0xffffffff, acc1, off);
    }
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc0));
        ff_act[k * QW4_MOE_FF + row] = (acc0 * sig) * acc1;
    }
}

__global__ void qw4_k_moe_down_add(
    const Qw4ExpertSlot* __restrict__ slots, const int* __restrict__ slot_row,
    const int* __restrict__ top_idx, const float* __restrict__ top_w,
    const int8_t* __restrict__ act_q8, const float* __restrict__ act_sc,
    const float* __restrict__ attn_proj, float* __restrict__ d_x
) {
    int row = blockIdx.x; // 0..2047
    int lane = threadIdx.x & 31;
    if (row >= QW4_DIM) return;
    const int n_groups = QW4_MOE_FF >> 5; // 16
    float total = 0.0f;
    for (int k = 0; k < QW4_TOPK; ++k) {
        int slot = slot_row[top_idx[k]];
        if (slot < 0) continue;
        if (lane < n_groups) {
            float wsc = __half2float(slots[slot].w2_s[row * n_groups + lane]);
            const uint4 w4 = *reinterpret_cast<const uint4*>(slots[slot].w2_p + ((row * QW4_MOE_FF) >> 1) + (lane << 4));
            int xb = k * QW4_MOE_FF + (lane << 5);
            float asc = act_sc[k * n_groups + lane];
            total += top_w[k] * qw4_dp4a_group(w4, *reinterpret_cast<const int4*>(act_q8 + xb), *reinterpret_cast<const int4*>(act_q8 + xb + 16), wsc, asc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffff, total, off);
    if (lane == 0) d_x[row] += attn_proj[row] + total;
}

__global__ void qw4_k_add(float* __restrict__ x, const float* __restrict__ a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += a[i];
}

__global__ void qw4_k_argmax(const float* __restrict__ logits, int* __restrict__ out_id, int vocab) {
    __shared__ float sv[32]; __shared__ int si[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float mx = -1e30f; int mi = 0;
    for (int i = tid; i < vocab; i += blockDim.x) { if (logits[i] > mx) { mx = logits[i]; mi = i; } }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, mx, off); int oi = __shfl_xor_sync(0xffffffff, mi, off);
        if (ov > mx) { mx = ov; mi = oi; }
    }
    if (lane == 0) { sv[warp] = mx; si[warp] = mi; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float v = (lane < nw) ? sv[lane] : -1e30f; int idx = (lane < nw) ? si[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, v, off); int oi = __shfl_xor_sync(0xffffffff, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) *out_id = idx;
    }
}

struct Qw4Layer {
    int is_full_attn;
    half* norm_w;
    // Linear Attn
    Qw4Q4Mat lin_qkv, lin_z, lin_a, lin_b, lin_out;
    half *lin_alog, *lin_dtbias, *lin_norm;
    half* d_lin_state; // [32, 128, 128]
    // Full Attn
    Qw4Q4Mat attn_q, attn_k, attn_v, attn_o;
    // MoE
    Qw4Q4Mat gate;
    Qw4Q4Mat sh_gu, sh_dn;
};

struct Qw4Engine {
    cudaStream_t stream;
    int max_seq, max_slots, used_slots;
    uint64_t step_tick;
    Qw4Q4Mat lm_head;
    half* final_norm_w;
    Qw4Layer layers[QW4_LAYERS];

    Qw4ExpertSlot* slots;
    Qw4ExpertSlot* d_slots;
    int slot_map[QW4_LAYERS][QW4_EXPERTS];
    int* d_slot_map;
    float task_bonus;
    float* d_task_bonus;
    int *d_pos, *d_miss_flag, *d_argmax, *d_top_idx;
    float *d_top_w;
    half *d_k_cache, *d_v_cache;
    float *d_x, *d_norm, *d_qkv, *d_z, *d_ab, *d_attn_out, *d_attn_proj, *d_ff_act, *d_gate_logits, *d_logits;
    int8_t* d_xq8; float* d_xsc;
    cudaGraphExec_t graph_greedy_exec;
};

static void* qw4_gpu_dup(const void* host, size_t n) {
    if (!host || !n) return nullptr;
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) return nullptr;
    cudaMemcpy(p, host, n, cudaMemcpyHostToDevice);
    return p;
}

EXPORT void* qw4_create(int max_seq, int max_slots) {
    Qw4Engine* e = (Qw4Engine*)calloc(1, sizeof(Qw4Engine));
    if (!e) return nullptr;
    cudaStreamCreate(&e->stream);
    e->max_seq = max_seq;
    e->max_slots = (max_slots > QW4_MAX_SLOTS) ? QW4_MAX_SLOTS : max_slots;
    e->slots = (Qw4ExpertSlot*)calloc(e->max_slots, sizeof(Qw4ExpertSlot));
    for (int l = 0; l < QW4_LAYERS; ++l)
        for (int ex = 0; ex < QW4_EXPERTS; ++ex) e->slot_map[l][ex] = -1;

    cudaMalloc(&e->d_x, QW4_DIM * sizeof(float));
    cudaMalloc(&e->d_norm, QW4_DIM * sizeof(float));
    cudaMalloc(&e->d_qkv, 8192 * sizeof(float));
    cudaMalloc(&e->d_z, 4096 * sizeof(float));
    cudaMalloc(&e->d_ab, 64 * sizeof(float));
    cudaMalloc(&e->d_attn_out, 4096 * sizeof(float));
    cudaMalloc(&e->d_attn_proj, QW4_DIM * sizeof(float));
    cudaMalloc(&e->d_ff_act, QW4_TOPK * QW4_MOE_FF * sizeof(float));
    cudaMalloc(&e->d_gate_logits, QW4_EXPERTS * sizeof(float));
    cudaMalloc(&e->d_logits, QW4_VOCAB * sizeof(float));
    cudaMalloc(&e->d_xq8, 4096 * sizeof(int8_t));
    cudaMalloc(&e->d_xsc, (4096 / 32 + 1) * sizeof(float));
    cudaMalloc(&e->d_pos, sizeof(int));
    cudaMalloc(&e->d_miss_flag, sizeof(int));
    cudaMalloc(&e->d_argmax, sizeof(int));
    cudaMalloc(&e->d_top_idx, 8 * sizeof(int));
    cudaMalloc(&e->d_top_w, 8 * sizeof(float));
    cudaMalloc(&e->d_task_bonus, sizeof(float));
    cudaMemset(e->d_task_bonus, 0, sizeof(float));
    cudaMalloc(&e->d_slot_map, QW4_LAYERS * QW4_EXPERTS * sizeof(int));
    cudaMemcpy(e->d_slot_map, e->slot_map, QW4_LAYERS * QW4_EXPERTS * sizeof(int), cudaMemcpyHostToDevice);

    size_t kv_bytes = (size_t)10 * 2 * max_seq * 256 * sizeof(half);
    cudaMalloc(&e->d_k_cache, kv_bytes);
    cudaMalloc(&e->d_v_cache, kv_bytes);

    for (int l = 0; l < QW4_LAYERS; ++l) {
        if (((l + 1) % 4) != 0) {
            cudaMalloc(&e->layers[l].d_lin_state, (size_t)32 * 128 * 128 * sizeof(half));
            cudaMemset(e->layers[l].d_lin_state, 0, (size_t)32 * 128 * 128 * sizeof(half));
        } else {
            e->layers[l].is_full_attn = 1;
        }
    }

    size_t w1s_b = (1024 * 2048 / 32) * sizeof(half), w1p_b = 1024 * 2048 / 2;
    size_t w2s_b = (2048 * 512 / 32) * sizeof(half), w2p_b = 2048 * 512 / 2;
    for (int i = 0; i < e->max_slots; ++i) {
        if (cudaMalloc(&e->slots[i].w1_s, w1s_b) != cudaSuccess ||
            cudaMalloc(&e->slots[i].w1_p, w1p_b) != cudaSuccess ||
            cudaMalloc(&e->slots[i].w2_s, w2s_b) != cudaSuccess ||
            cudaMalloc(&e->slots[i].w2_p, w2p_b) != cudaSuccess) {
            e->max_slots = i;
            break;
        }
        e->slots[i].layer = -1; e->slots[i].exp_id = -1;
    }
    if (e->max_slots > 0) {
        cudaMalloc(&e->d_slots, e->max_slots * sizeof(Qw4ExpertSlot));
        cudaMemcpy(e->d_slots, e->slots, e->max_slots * sizeof(Qw4ExpertSlot), cudaMemcpyHostToDevice);
    }
    return e;
}

EXPORT void qw4_set_q4_mat(void* handle, int kind, int layer, const void* sc, const void* pk, int out_f, int in_f) {
    Qw4Engine* e = (Qw4Engine*)handle;
    Qw4Q4Mat m; m.out_f = out_f; m.in_f = in_f;
    m.d_sc = (half*)qw4_gpu_dup(sc, (size_t)(out_f * in_f / 32) * sizeof(half));
    m.d_pk = (uint8_t*)qw4_gpu_dup(pk, (size_t)(out_f * in_f / 2));
    if (kind == 0) e->lm_head = m;
    else if (kind == 1) e->layers[layer].lin_qkv = m;
    else if (kind == 2) e->layers[layer].lin_z = m;
    else if (kind == 3) e->layers[layer].lin_a = m;
    else if (kind == 4) e->layers[layer].lin_b = m;
    else if (kind == 5) e->layers[layer].lin_out = m;
    else if (kind == 6) e->layers[layer].attn_q = m;
    else if (kind == 7) e->layers[layer].attn_k = m;
    else if (kind == 8) e->layers[layer].attn_v = m;
    else if (kind == 9) e->layers[layer].attn_o = m;
    else if (kind == 10) e->layers[layer].gate = m;
}

EXPORT void qw4_set_f16_vec(void* handle, int kind, int layer, const void* w, int n) {
    Qw4Engine* e = (Qw4Engine*)handle;
    half* p = (half*)qw4_gpu_dup(w, (size_t)n * sizeof(half));
    if (kind == 0) e->final_norm_w = p;
    else if (kind == 1) e->layers[layer].norm_w = p;
    else if (kind == 2) e->layers[layer].lin_alog = p;
    else if (kind == 3) e->layers[layer].lin_dtbias = p;
    else if (kind == 4) e->layers[layer].lin_norm = p;
}

EXPORT void qw4_set_task_bonus(void* handle, float bonus) {
    Qw4Engine* e = (Qw4Engine*)handle;
    if (e) {
        e->task_bonus = bonus;
        cudaMemcpyAsync(e->d_task_bonus, &e->task_bonus, sizeof(float), cudaMemcpyHostToDevice, e->stream);
    }
}

EXPORT int qw4_upload_expert_q4(
    void* handle, int layer, int exp_id,
    const void* w1_sc, const void* w1_pk, const void* w2_sc, const void* w2_pk
) {
    Qw4Engine* e = (Qw4Engine*)handle;
    if (e->slot_map[layer][exp_id] >= 0) return e->slot_map[layer][exp_id];
    int slot = -1;
    if (e->used_slots < e->max_slots) slot = e->used_slots++;
    else {
        uint64_t oldest = UINT64_MAX;
        for (int i = 0; i < e->max_slots; ++i)
            if (e->slots[i].last_used < oldest) { oldest = e->slots[i].last_used; slot = i; }
        e->slot_map[e->slots[slot].layer][e->slots[slot].exp_id] = -1;
    }
    cudaMemcpyAsync(e->slots[slot].w1_s, w1_sc, (1024 * 2048 / 32) * sizeof(half), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->slots[slot].w1_p, w1_pk, 1024 * 2048 / 2, cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->slots[slot].w2_s, w2_sc, (2048 * 512 / 32) * sizeof(half), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->slots[slot].w2_p, w2_pk, 2048 * 512 / 2, cudaMemcpyHostToDevice, e->stream);
    e->slots[slot].layer = layer; e->slots[slot].exp_id = exp_id; e->slots[slot].last_used = ++e->step_tick;
    e->slot_map[layer][exp_id] = slot;
    cudaMemcpyAsync(e->d_slot_map, e->slot_map, QW4_LAYERS * QW4_EXPERTS * sizeof(int), cudaMemcpyHostToDevice, e->stream);
    return slot;
}

static void qw4_emit_token(Qw4Engine* e, cudaStream_t st, int compute_logits) {
    cudaMemsetAsync(e->d_miss_flag, 0, sizeof(int), st);
    int full_idx = 0;
    for (int l = 0; l < QW4_LAYERS; ++l) {
        Qw4Layer* L = &e->layers[l];
        qw4_k_rmsnorm<<<1, 256, 0, st>>>(e->d_x, L->norm_w, e->d_norm, QW4_DIM);
        qw4_k_quantize_q8<<<(QW4_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_norm, e->d_xq8, e->d_xsc, QW4_DIM);

        if (!L->is_full_attn) {
            qw4_k_matvec_q4_dp4a<<<8192, 32, 0, st>>>(L->lin_qkv.d_sc, L->lin_qkv.d_pk, e->d_xq8, e->d_xsc, e->d_qkv, 8192, QW4_DIM);
            qw4_k_matvec_q4_dp4a<<<4096, 32, 0, st>>>(L->lin_z.d_sc, L->lin_z.d_pk, e->d_xq8, e->d_xsc, e->d_z, 4096, QW4_DIM);
            qw4_k_matvec_q4_dp4a<<<32, 32, 0, st>>>(L->lin_a.d_sc, L->lin_a.d_pk, e->d_xq8, e->d_xsc, e->d_ab, 32, QW4_DIM);
            qw4_k_matvec_q4_dp4a<<<32, 32, 0, st>>>(L->lin_b.d_sc, L->lin_b.d_pk, e->d_xq8, e->d_xsc, e->d_ab + 32, 32, QW4_DIM);
            qw4_k_linear_attn_step<<<32, 128, 0, st>>>(e->d_qkv, e->d_z, e->d_ab, L->lin_alog, L->lin_dtbias, L->lin_norm, L->d_lin_state, e->d_attn_out);
            qw4_k_quantize_q8<<<(4096 / 32 + 3) / 4, 128, 0, st>>>(e->d_attn_out, e->d_xq8, e->d_xsc, 4096);
            qw4_k_matvec_q4_dp4a<<<QW4_DIM, 32, 0, st>>>(L->lin_out.d_sc, L->lin_out.d_pk, e->d_xq8, e->d_xsc, e->d_attn_proj, QW4_DIM, 4096);
        } else {
            qw4_k_matvec_q4_dp4a<<<4096, 32, 0, st>>>(L->attn_q.d_sc, L->attn_q.d_pk, e->d_xq8, e->d_xsc, e->d_qkv, 4096, QW4_DIM);
            qw4_k_matvec_q4_dp4a<<<512, 32, 0, st>>>(L->attn_k.d_sc, L->attn_k.d_pk, e->d_xq8, e->d_xsc, e->d_qkv + 4096, 512, QW4_DIM);
            qw4_k_matvec_q4_dp4a<<<512, 32, 0, st>>>(L->attn_v.d_sc, L->attn_v.d_pk, e->d_xq8, e->d_xsc, e->d_qkv + 4608, 512, QW4_DIM);
            qw4_k_full_attn_step<<<16, 256, 0, st>>>(e->d_qkv, e->d_qkv + 4096, e->d_qkv + 4608, e->d_pos, e->max_seq, full_idx++, e->d_k_cache, e->d_v_cache, e->d_attn_out);
            qw4_k_quantize_q8<<<(4096 / 32 + 3) / 4, 128, 0, st>>>(e->d_attn_out, e->d_xq8, e->d_xsc, 4096);
            qw4_k_matvec_q4_dp4a<<<QW4_DIM, 32, 0, st>>>(L->attn_o.d_sc, L->attn_o.d_pk, e->d_xq8, e->d_xsc, e->d_attn_proj, QW4_DIM, 4096);
        }

        // MoE (Gate -> TopK8 -> Fused Up+SwiGLU -> Batched Q8 -> Fused Down+Residual)
        qw4_k_quantize_q8<<<(QW4_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_norm, e->d_xq8, e->d_xsc, QW4_DIM);
        const int* slot_row = e->d_slot_map + l * QW4_EXPERTS;
        qw4_k_matvec_q4_dp4a<<<QW4_EXPERTS, 32, 0, st>>>(L->gate.d_sc, L->gate.d_pk, e->d_xq8, e->d_xsc, e->d_gate_logits, QW4_EXPERTS, QW4_DIM);
        qw4_k_topk8_softmax<<<1, 1, 0, st>>>(e->d_gate_logits, slot_row, e->d_task_bonus, e->d_top_idx, e->d_top_w, e->d_miss_flag);
        qw4_k_moe_up_swiglu<<<dim3(QW4_MOE_FF, QW4_TOPK), 32, 0, st>>>(e->d_slots, slot_row, e->d_top_idx, e->d_xq8, e->d_xsc, e->d_ff_act);
        qw4_k_quantize_q8<<<(QW4_TOPK * QW4_MOE_FF / 32 + 3) / 4, 128, 0, st>>>(e->d_ff_act, e->d_xq8, e->d_xsc, QW4_TOPK * QW4_MOE_FF);
        qw4_k_moe_down_add<<<QW4_DIM, 32, 0, st>>>(e->d_slots, slot_row, e->d_top_idx, e->d_top_w, e->d_xq8, e->d_xsc, e->d_attn_proj, e->d_x);
    }

    if (compute_logits) {
        qw4_k_rmsnorm<<<1, 256, 0, st>>>(e->d_x, e->final_norm_w, e->d_norm, QW4_DIM);
        qw4_k_quantize_q8<<<(QW4_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_norm, e->d_xq8, e->d_xsc, QW4_DIM);
        qw4_k_matvec_q4_dp4a<<<QW4_VOCAB, 32, 0, st>>>(e->lm_head.d_sc, e->lm_head.d_pk, e->d_xq8, e->d_xsc, e->d_logits, QW4_VOCAB, QW4_DIM);
        qw4_k_argmax<<<1, 256, 0, st>>>(e->d_logits, e->d_argmax, QW4_VOCAB);
    }
}

EXPORT int qw4_forward_token_cpp(void* handle, const float* host_embed_f32, const float* host_ple_f32, int pos, int compute_logits) {
    Qw4Engine* e = (Qw4Engine*)handle;
    cudaStream_t st = e->stream;
    cudaMemcpyAsync(e->d_x, host_embed_f32, QW4_DIM * sizeof(float), cudaMemcpyHostToDevice, st);
    if (host_ple_f32) {
        cudaMemcpyAsync(e->d_attn_proj, host_ple_f32, QW4_DIM * sizeof(float), cudaMemcpyHostToDevice, st);
        qw4_k_add<<<QW4_DIM / 256, 256, 0, st>>>(e->d_x, e->d_attn_proj, QW4_DIM);
    }
    cudaMemcpyAsync(e->d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, st);

    if (compute_logits) {
        if (!e->graph_greedy_exec) {
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                qw4_emit_token(e, st, 1);
                if (cudaStreamEndCapture(st, &g) == cudaSuccess && g) {
                    cudaGraphInstantiate(&e->graph_greedy_exec, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                }
            }
        }
        if (e->graph_greedy_exec) cudaGraphLaunch(e->graph_greedy_exec, st);
        else qw4_emit_token(e, st, 1);

        int next_id = 0, miss = 0;
        cudaMemcpyAsync(&next_id, e->d_argmax, sizeof(int), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(&miss, e->d_miss_flag, sizeof(int), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        return next_id;
    }
    qw4_emit_token(e, st, 0);
    cudaStreamSynchronize(st);
    return 0;
}

EXPORT void qw4_destroy(void* handle) {
    Qw4Engine* e = (Qw4Engine*)handle;
    if (!e) return;
    if (e->graph_greedy_exec) cudaGraphExecDestroy(e->graph_greedy_exec);
    cudaStreamDestroy(e->stream);
    if (e->slots) {
        for (int i = 0; i < e->max_slots; ++i) {
            if (e->slots[i].w1_s) cudaFree(e->slots[i].w1_s);
            if (e->slots[i].w1_p) cudaFree(e->slots[i].w1_p);
            if (e->slots[i].w2_s) cudaFree(e->slots[i].w2_s);
            if (e->slots[i].w2_p) cudaFree(e->slots[i].w2_p);
        }
        free(e->slots);
    }
    for (int l = 0; l < QW4_LAYERS; ++l) if (e->layers[l].d_lin_state) cudaFree(e->layers[l].d_lin_state);
    cudaFree(e->d_x); cudaFree(e->d_norm); cudaFree(e->d_qkv); cudaFree(e->d_z); cudaFree(e->d_ab);
    cudaFree(e->d_attn_out); cudaFree(e->d_attn_proj); cudaFree(e->d_ff_act); cudaFree(e->d_gate_logits);
    cudaFree(e->d_logits); cudaFree(e->d_xq8); cudaFree(e->d_xsc); cudaFree(e->d_pos);
    cudaFree(e->d_miss_flag); cudaFree(e->d_argmax); cudaFree(e->d_top_idx); cudaFree(e->d_top_w);
    cudaFree(e->d_task_bonus); cudaFree(e->d_slot_map); cudaFree(e->d_k_cache); cudaFree(e->d_v_cache);
    if (e->d_slots) cudaFree(e->d_slots);
    free(e);
}
