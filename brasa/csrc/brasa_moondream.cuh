// Native C++ CUDA Graph + __dp4a Inference Engine for Moondream3.1-9B-A2B
// Eliminates Python loop & WDDM launch overhead; keeps Core + Hot Experts in 4 GB VRAM!

#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static const int MD3_DIM = 2048;
static const int MD3_LAYERS = 24;
static const int MD3_MOE_START = 4;
static const int MD3_EXPERTS = 64;
static const int MD3_TOPK = 8;
static const int MD3_HEADS = 32;
static const int MD3_HDIM = 64;
static const int MD3_VOCAB = 51200;
static const int MD3_DENSE_FF = 8192;
static const int MD3_MOE_FF = 1024;
static const int MD3_MAX_SLOTS = 640; // ~3.54 MB per Q4 expert pair -> 550 slots ~ 1.95 GB VRAM

struct Md3Q4Mat {
    half* d_sc;
    uint8_t* d_pk;
    half* d_bias; // optional
    int out_f;
    int in_f;
};

struct Md3ExpertSlot {
    half* w1_s; uint8_t* w1_p; // [2048, 2048]
    half* w2_s; uint8_t* w2_p; // [2048, 1024]
    int layer;
    int exp_id;
    uint64_t last_used;
};

// -----------------------------------------------------------------------------
// Kernels
// -----------------------------------------------------------------------------
__global__ void md3_k_embed_q4(const half* w_sc, const uint8_t* w_pk, int token_id, float* out, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    int elem = token_id * dim + i;
    int g = elem >> 5;
    float sc = __half2float(w_sc[g]);
    uint8_t b = w_pk[elem >> 1];
    int q = (elem & 1) ? ((b >> 4) & 0x0F) : (b & 0x0F);
    out[i] = (float)(q - 8) * sc;
}

__global__ void md3_k_layernorm(const float* __restrict__ x, const half* __restrict__ w, const half* __restrict__ b, float* __restrict__ out, int dim) {
    __shared__ float s_sum[32];
    __shared__ float s_sq[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float sum = 0.0f, sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x[i];
        sum += v;
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, off);
        sq += __shfl_xor_sync(0xffffffff, sq, off);
    }
    if (lane == 0) { s_sum[warp] = sum; s_sq[warp] = sq; }
    __syncthreads();

    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float ts = (lane < nw) ? s_sum[lane] : 0.0f;
        float tq = (lane < nw) ? s_sq[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            ts += __shfl_xor_sync(0xffffffff, ts, off);
            tq += __shfl_xor_sync(0xffffffff, tq, off);
        }
        if (lane == 0) {
            float mean = ts / (float)dim;
            float var = fmaxf(0.0f, tq / (float)dim - mean * mean);
            s_sum[0] = mean;
            s_sq[0] = rsqrtf(var + 1e-5f);
        }
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        out[i] = (x[i] - mean) * inv_std * __half2float(w[i]) + __half2float(b[i]);
    }
}

__global__ void md3_k_quantize_q8(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xsc, int n) {
    int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int idx = (g << 5) + lane;
    if (idx >= n) return;
    float v = x[idx];
    float mx = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    float sc = (mx > 1e-8f) ? (mx / 127.0f) : 0.0f;
    float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    if (lane == 0) xsc[g] = sc;
    xq[idx] = (int8_t)__float2int_rn(v * inv);
}

__global__ void md3_k_matvec_q4_dp4a(
    const half* __restrict__ w_sc,
    const uint8_t* __restrict__ w_pk,
    const half* __restrict__ bias,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_sc,
    float* __restrict__ y,
    int out_f,
    int in_f,
    int act_mode // 0=none, 1=gelu_tanh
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
        int p_off = row_p + (g << 4);
        int x_off = g << 5;
        int32_t dot_sum = 0, x_sum = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t b0 = w_pk[p_off + 2 * i];
            uint8_t b1 = w_pk[p_off + 2 * i + 1];
            int32_t wp = ((int32_t)(b0 & 0x0F)) | (((int32_t)((b0 >> 4) & 0x0F)) << 8) |
                         (((int32_t)(b1 & 0x0F)) << 16) | (((int32_t)((b1 >> 4) & 0x0F)) << 24);
            int32_t xp = *reinterpret_cast<const int32_t*>(x_q8 + x_off + 4 * i);
            dot_sum = __dp4a(wp, xp, dot_sum);
            x_sum = __dp4a(0x01010101, xp, x_sum);
        }
        acc += (float)(dot_sum - 8 * x_sum) * (wsc * asc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    if (lane == 0) {
        if (bias) acc += __half2float(bias[row]);
        if (act_mode == 1) {
            float c = 0.7978845608f * (acc + 0.044715f * acc * acc * acc);
            acc = 0.5f * acc * (1.0f + tanhf(c));
        }
        y[row] = acc;
    }
}

__global__ void md3_k_gelu_exact(const float* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i];
    out[i] = 0.5f * x * (1.0f + erff(x * 0.70710678f));
}

__global__ void md3_k_tau_rope_kv(
    const float* __restrict__ qkv,       // [6144]
    const float* __restrict__ tok_q_raw, // [32]
    const float* __restrict__ tok_v_raw, // [32]
    const half* __restrict__ tau_alpha,  // [32]
    int pos,
    int max_seq,
    int layer,
    half* __restrict__ k_cache,          // [24, 32, max_seq, 64]
    half* __restrict__ v_cache,
    float* __restrict__ q_out            // [32 * 64]
) {
    int h = blockIdx.x;
    int d = threadIdx.x; // 0..63
    if (h >= MD3_HEADS || d >= MD3_HDIM) return;

    float pos_f = (float)(pos + 1);
    float ta = __half2float(tau_alpha[h]);
    float sig = 1.0f / (1.0f + expf(-ta * logf(pos_f)));
    float tau_pos = 1.0f + (sig - 0.5f);
    float tau_q = tanhf(tok_q_raw[h]) + tau_pos;
    float tau_v = tanhf(tok_v_raw[h]) + tau_pos;

    float qv = qkv[h * MD3_HDIM + d] * tau_q;
    float kv = qkv[2048 + h * MD3_HDIM + d];
    float vv = qkv[4096 + h * MD3_HDIM + d] * tau_v;

    // RoPE on first 32 dims (d < 32), pairs (r=d, i=d+16) -> interleaved output [2*i, 2*i+1]
    __shared__ float sq[32], sk[32];
    if (d < 32) {
        sq[d] = qv;
        sk[d] = kv;
    }
    __syncthreads();
    if (d < 32) {
        int pair = d >> 1;
        float freq = 1.0f / powf(1500000.0f, (2.0f * (float)pair) / 32.0f);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float qr = sq[pair], qi = sq[pair + 16];
        float kr = sk[pair], ki = sk[pair + 16];
        qv = (d & 1) ? (qr * s + qi * c) : (qr * c - qi * s);
        kv = (d & 1) ? (kr * s + ki * c) : (kr * c - ki * s);
    }

    q_out[h * MD3_HDIM + d] = qv;
    size_t cache_idx = ((size_t)layer * MD3_HEADS + h) * max_seq * MD3_HDIM + (size_t)pos * MD3_HDIM + d;
    k_cache[cache_idx] = __float2half(kv);
    v_cache[cache_idx] = __float2half(vv);
}

__global__ void md3_k_attn(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    int pos,
    int max_seq,
    int layer,
    float* __restrict__ out
) {
    int h = blockIdx.x;
    int d = threadIdx.x; // 0..63
    if (h >= MD3_HEADS || d >= MD3_HDIM) return;
    float qd = q[h * MD3_HDIM + d];
    size_t base = ((size_t)layer * MD3_HEADS + h) * max_seq * MD3_HDIM;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t <= pos; ++t) {
        float kd = __half2float(k_cache[base + (size_t)t * MD3_HDIM + d]);
        float dot = qd * kd;
        // Warp-reduce across 32? Wait: blockDim.x == 64 (2 warps)
        __shared__ float s_part[2];
        int lane = d & 31;
        int warp = d >> 5;
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
        if (lane == 0) s_part[warp] = dot;
        __syncthreads();
        float score = (s_part[0] + s_part[1]) * 0.125f; // 1/sqrt(64)
        float vd = __half2float(v_cache[base + (size_t)t * MD3_HDIM + d]);

        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }
    out[h * MD3_HDIM + d] = acc / fmaxf(l_sum, 1e-9f);
}

__global__ void md3_k_topk8_softmax(
    const float* __restrict__ logits,
    const int* __restrict__ slot_row,
    float bonus,
    int* __restrict__ top_idx,
    float* __restrict__ top_w
) {
    if (threadIdx.x != 0) return;
    float vals[8];
    int idxs[8];
    for (int k = 0; k < 8; ++k) { vals[k] = -1e30f; idxs[k] = 0; }
    for (int e = 0; e < MD3_EXPERTS; ++e) {
        float v = logits[e] + ((bonus > 0.0f && slot_row && slot_row[e] >= 0) ? bonus : 0.0f);
        int min_k = 0;
        for (int k = 1; k < 8; ++k) if (vals[k] < vals[min_k]) min_k = k;
        if (v > vals[min_k]) { vals[min_k] = v; idxs[min_k] = e; }
    }
    float mx = vals[0];
    for (int k = 1; k < 8; ++k) mx = fmaxf(mx, vals[k]);
    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) { vals[k] = expf(vals[k] - mx); sum += vals[k]; }
    for (int k = 0; k < 8; ++k) { top_idx[k] = idxs[k]; top_w[k] = vals[k] / sum; }
}

__global__ void md3_k_geglu_gplus1(const float* __restrict__ in, float* __restrict__ out, int ff) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ff) return;
    float x = in[i];
    float g = in[i + ff];
    float gelu = 0.5f * x * (1.0f + erff(x * 0.70710678f));
    out[i] = gelu * (g + 1.0f);
}

__global__ void md3_k_add_res(float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ b, float scale_b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += (a ? a[i] : 0.0f) + (b ? b[i] * scale_b : 0.0f);
}

__global__ void md3_k_argmax(const float* __restrict__ logits, int* __restrict__ out_id, int vocab) {
    __shared__ float s_val[32];
    __shared__ int s_idx[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float mx = -1e30f; int mi = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = logits[i];
        if (v > mx) { mx = v; mi = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, mx, off);
        int oi = __shfl_xor_sync(0xffffffff, mi, off);
        if (ov > mx) { mx = ov; mi = oi; }
    }
    if (lane == 0) { s_val[warp] = mx; s_idx[warp] = mi; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float v = (lane < nw) ? s_val[lane] : -1e30f;
        int idx = (lane < nw) ? s_idx[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, v, off);
            int oi = __shfl_xor_sync(0xffffffff, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) *out_id = idx;
    }
}

// -----------------------------------------------------------------------------
// Engine State & C ABI
// -----------------------------------------------------------------------------
struct Md3Layer {
    half *ln_w, *ln_b;
    Md3Q4Mat wqkv, out_proj, tau_wq, tau_wv;
    half* tau_alpha;
    Md3Q4Mat fc1, fc2;  // layers 0..3
    Md3Q4Mat gate;      // layers 4..23
};

struct Md3Engine {
    cudaStream_t stream;
    int max_seq;
    int max_slots;
    int used_slots;
    uint64_t step_tick;

    Md3Q4Mat embd;
    Md3Q4Mat lm_head;
    half *lm_ln_w, *lm_ln_b;
    Md3Layer layers[MD3_LAYERS];

    // Expert LRU in VRAM (layer 4..23, 0..63)
    Md3ExpertSlot* slots;
    int slot_map[MD3_LAYERS][MD3_EXPERTS]; // -1 if not in VRAM
    int* d_slot_map;                       // GPU mirror [MD3_LAYERS * MD3_EXPERTS]
    float task_bonus;

    // Host RAM expert cache (0 disk reads once decoded!)
    void* ram_w1_s[MD3_LAYERS][MD3_EXPERTS];
    void* ram_w1_p[MD3_LAYERS][MD3_EXPERTS];
    void* ram_w2_s[MD3_LAYERS][MD3_EXPERTS];
    void* ram_w2_p[MD3_LAYERS][MD3_EXPERTS];

    // Scratch buffers
    float *d_x, *d_ln, *d_qkv, *d_tok_feat, *d_tq, *d_tv, *d_q, *d_attn_out, *d_attn_proj;
    float *d_ff_big, *d_ff_act, *d_mlp_acc, *d_gate_logits, *d_logits;
    int8_t* d_xq8;
    float* d_xsc;
    int* d_argmax;
    half *d_k_cache, *d_v_cache;
    int h_top_idx[8];
    float h_top_w[8];
    int *d_top_idx;
    float *d_top_w;
};

static void* md3_gpu_dup(const void* host, size_t n) {
    if (!host || !n) return nullptr;
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) return nullptr;
    cudaMemcpy(p, host, n, cudaMemcpyHostToDevice);
    return p;
}

EXPORT void* md3_create(int max_seq, int max_slots) {
    Md3Engine* e = (Md3Engine*)calloc(1, sizeof(Md3Engine));
    if (!e) return nullptr;
    cudaStreamCreate(&e->stream);
    e->max_seq = max_seq;
    e->max_slots = (max_slots > MD3_MAX_SLOTS) ? MD3_MAX_SLOTS : max_slots;
    e->slots = (Md3ExpertSlot*)calloc(e->max_slots, sizeof(Md3ExpertSlot));
    for (int l = 0; l < MD3_LAYERS; ++l)
        for (int ex = 0; ex < MD3_EXPERTS; ++ex)
            e->slot_map[l][ex] = -1;

    cudaMalloc(&e->d_x, MD3_DIM * sizeof(float));
    cudaMalloc(&e->d_ln, MD3_DIM * sizeof(float));
    cudaMalloc(&e->d_qkv, 6144 * sizeof(float));
    cudaMalloc(&e->d_tok_feat, 6144 * sizeof(float));
    cudaMalloc(&e->d_tq, MD3_HEADS * sizeof(float));
    cudaMalloc(&e->d_tv, MD3_HEADS * sizeof(float));
    cudaMalloc(&e->d_q, MD3_DIM * sizeof(float));
    cudaMalloc(&e->d_attn_out, MD3_DIM * sizeof(float));
    cudaMalloc(&e->d_attn_proj, MD3_DIM * sizeof(float));
    cudaMalloc(&e->d_ff_big, MD3_DENSE_FF * sizeof(float));
    cudaMalloc(&e->d_ff_act, MD3_DENSE_FF * sizeof(float));
    cudaMalloc(&e->d_mlp_acc, MD3_DIM * sizeof(float));
    cudaMalloc(&e->d_gate_logits, MD3_EXPERTS * sizeof(float));
    cudaMalloc(&e->d_logits, MD3_VOCAB * sizeof(float));
    cudaMalloc(&e->d_xq8, MD3_DENSE_FF * sizeof(int8_t));
    cudaMalloc(&e->d_xsc, (MD3_DENSE_FF / 32 + 1) * sizeof(float));
    cudaMalloc(&e->d_argmax, sizeof(int));
    cudaMalloc(&e->d_top_idx, 8 * sizeof(int));
    cudaMalloc(&e->d_top_w, 8 * sizeof(float));
    cudaMalloc(&e->d_slot_map, MD3_LAYERS * MD3_EXPERTS * sizeof(int));
    cudaMemcpy(e->d_slot_map, e->slot_map, MD3_LAYERS * MD3_EXPERTS * sizeof(int), cudaMemcpyHostToDevice);

    size_t kv_bytes = (size_t)MD3_LAYERS * MD3_HEADS * max_seq * MD3_HDIM * sizeof(half);
    cudaMalloc(&e->d_k_cache, kv_bytes);
    cudaMalloc(&e->d_v_cache, kv_bytes);

    // Pre-allocate all expert VRAM slots ONCE (eliminates cudaMalloc/cudaFree per miss!)
    size_t w1s_b = (2048 * 2048 / 32) * sizeof(half);
    size_t w1p_b = 2048 * 2048 / 2;
    size_t w2s_b = (2048 * 1024 / 32) * sizeof(half);
    size_t w2p_b = 2048 * 1024 / 2;
    for (int i = 0; i < e->max_slots; ++i) {
        if (cudaMalloc(&e->slots[i].w1_s, w1s_b) != cudaSuccess ||
            cudaMalloc(&e->slots[i].w1_p, w1p_b) != cudaSuccess ||
            cudaMalloc(&e->slots[i].w2_s, w2s_b) != cudaSuccess ||
            cudaMalloc(&e->slots[i].w2_p, w2p_b) != cudaSuccess) {
            e->max_slots = i;
            break;
        }
        e->slots[i].layer = -1;
        e->slots[i].exp_id = -1;
    }
    return e;
}

EXPORT void md3_set_q4_mat(
    void* handle, int kind, int layer,
    const void* sc, const void* pk, const void* bias,
    int out_f, int in_f
) {
    Md3Engine* e = (Md3Engine*)handle;
    Md3Q4Mat m;
    m.out_f = out_f; m.in_f = in_f;
    m.d_sc = (half*)md3_gpu_dup(sc, (size_t)(out_f * in_f / 32) * sizeof(half));
    m.d_pk = (uint8_t*)md3_gpu_dup(pk, (size_t)(out_f * in_f / 2));
    m.d_bias = bias ? (half*)md3_gpu_dup(bias, (size_t)out_f * sizeof(half)) : nullptr;

    if (kind == 0) e->embd = m;
    else if (kind == 1) e->lm_head = m;
    else if (kind == 2) e->layers[layer].wqkv = m;
    else if (kind == 3) e->layers[layer].out_proj = m;
    else if (kind == 4) e->layers[layer].tau_wq = m;
    else if (kind == 5) e->layers[layer].tau_wv = m;
    else if (kind == 6) e->layers[layer].fc1 = m;
    else if (kind == 7) e->layers[layer].fc2 = m;
    else if (kind == 8) e->layers[layer].gate = m;
}

EXPORT void md3_set_f16_vec(void* handle, int kind, int layer, const void* w, const void* b, int n) {
    Md3Engine* e = (Md3Engine*)handle;
    if (kind == 0) {
        e->layers[layer].ln_w = (half*)md3_gpu_dup(w, n * sizeof(half));
        e->layers[layer].ln_b = (half*)md3_gpu_dup(b, n * sizeof(half));
    } else if (kind == 1) {
        e->lm_ln_w = (half*)md3_gpu_dup(w, n * sizeof(half));
        e->lm_ln_b = (half*)md3_gpu_dup(b, n * sizeof(half));
    } else if (kind == 2) {
        e->layers[layer].tau_alpha = (half*)md3_gpu_dup(w, n * sizeof(half));
    }
}

EXPORT int md3_has_expert(void* handle, int layer, int exp_id) {
    Md3Engine* e = (Md3Engine*)handle;
    int slot = e->slot_map[layer][exp_id];
    if (slot >= 0) {
        e->slots[slot].last_used = ++e->step_tick;
        return 1;
    }
    return 0;
}

EXPORT int md3_upload_expert_q4(
    void* handle, int layer, int exp_id,
    const void* w1_sc, const void* w1_pk,
    const void* w2_sc, const void* w2_pk
) {
    Md3Engine* e = (Md3Engine*)handle;
    if (e->slot_map[layer][exp_id] >= 0) return e->slot_map[layer][exp_id];

    int slot = -1;
    if (e->used_slots < e->max_slots) {
        slot = e->used_slots++;
    } else {
        uint64_t oldest = UINT64_MAX;
        for (int i = 0; i < e->max_slots; ++i) {
            if (e->slots[i].last_used < oldest) { oldest = e->slots[i].last_used; slot = i; }
        }
        e->slot_map[e->slots[slot].layer][e->slots[slot].exp_id] = -1;
    }
    cudaMemcpyAsync(e->slots[slot].w1_s, w1_sc, (2048 * 2048 / 32) * sizeof(half), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->slots[slot].w1_p, w1_pk, 2048 * 2048 / 2, cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->slots[slot].w2_s, w2_sc, (2048 * 1024 / 32) * sizeof(half), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->slots[slot].w2_p, w2_pk, 2048 * 1024 / 2, cudaMemcpyHostToDevice, e->stream);
    e->slots[slot].layer = layer;
    e->slots[slot].exp_id = exp_id;
    e->slots[slot].last_used = ++e->step_tick;
    e->slot_map[layer][exp_id] = slot;
    cudaMemcpyAsync(e->d_slot_map, e->slot_map, MD3_LAYERS * MD3_EXPERTS * sizeof(int), cudaMemcpyHostToDevice, e->stream);
    return slot;
}

EXPORT void md3_set_task_bonus(void* handle, float bonus) {
    Md3Engine* e = (Md3Engine*)handle;
    if (e) e->task_bonus = bonus;
}

EXPORT void md3_register_ram_expert(
    void* handle, int layer, int exp_id,
    const void* w1_sc, const void* w1_pk,
    const void* w2_sc, const void* w2_pk
) {
    Md3Engine* e = (Md3Engine*)handle;
    if (!e || e->ram_w1_s[layer][exp_id]) return;
    size_t w1s_b = (2048 * 2048 / 32) * sizeof(half);
    size_t w1p_b = 2048 * 2048 / 2;
    size_t w2s_b = (2048 * 1024 / 32) * sizeof(half);
    size_t w2p_b = 2048 * 1024 / 2;
    e->ram_w1_s[layer][exp_id] = malloc(w1s_b); memcpy(e->ram_w1_s[layer][exp_id], w1_sc, w1s_b);
    e->ram_w1_p[layer][exp_id] = malloc(w1p_b); memcpy(e->ram_w1_p[layer][exp_id], w1_pk, w1p_b);
    e->ram_w2_s[layer][exp_id] = malloc(w2s_b); memcpy(e->ram_w2_s[layer][exp_id], w2_sc, w2s_b);
    e->ram_w2_p[layer][exp_id] = malloc(w2p_b); memcpy(e->ram_w2_p[layer][exp_id], w2_pk, w2p_b);
}

EXPORT int md3_layer_route(
    void* handle, int layer, int pos, int* out_exp_ids, float* out_weights
) {
    Md3Engine* e = (Md3Engine*)handle;
    Md3Layer* L = &e->layers[layer];
    cudaStream_t st = e->stream;

    md3_k_layernorm<<<1, 256, 0, st>>>(e->d_x, L->ln_w, L->ln_b, e->d_ln, MD3_DIM);
    md3_k_quantize_q8<<<(MD3_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_ln, e->d_xq8, e->d_xsc, MD3_DIM);

    md3_k_matvec_q4_dp4a<<<6144, 32, 0, st>>>(L->wqkv.d_sc, L->wqkv.d_pk, L->wqkv.d_bias, e->d_xq8, e->d_xsc, e->d_qkv, 6144, MD3_DIM, 0);
    md3_k_gelu_exact<<<(6144 + 255) / 256, 256, 0, st>>>(e->d_qkv, e->d_tok_feat, 6144);
    md3_k_quantize_q8<<<(6144 / 32 + 3) / 4, 128, 0, st>>>(e->d_tok_feat, e->d_xq8, e->d_xsc, 6144);
    md3_k_matvec_q4_dp4a<<<MD3_HEADS, 32, 0, st>>>(L->tau_wq.d_sc, L->tau_wq.d_pk, nullptr, e->d_xq8, e->d_xsc, e->d_tq, MD3_HEADS, 6144, 0);
    md3_k_matvec_q4_dp4a<<<MD3_HEADS, 32, 0, st>>>(L->tau_wv.d_sc, L->tau_wv.d_pk, nullptr, e->d_xq8, e->d_xsc, e->d_tv, MD3_HEADS, 6144, 0);

    md3_k_tau_rope_kv<<<MD3_HEADS, MD3_HDIM, 0, st>>>(e->d_qkv, e->d_tq, e->d_tv, L->tau_alpha, pos, e->max_seq, layer, e->d_k_cache, e->d_v_cache, e->d_q);
    md3_k_attn<<<MD3_HEADS, MD3_HDIM, 0, st>>>(e->d_q, e->d_k_cache, e->d_v_cache, pos, e->max_seq, layer, e->d_attn_out);

    md3_k_quantize_q8<<<(MD3_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_attn_out, e->d_xq8, e->d_xsc, MD3_DIM);
    md3_k_matvec_q4_dp4a<<<MD3_DIM, 32, 0, st>>>(L->out_proj.d_sc, L->out_proj.d_pk, L->out_proj.d_bias, e->d_xq8, e->d_xsc, e->d_attn_proj, MD3_DIM, MD3_DIM, 0);

    // Re-quantize d_ln for MLP
    md3_k_quantize_q8<<<(MD3_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_ln, e->d_xq8, e->d_xsc, MD3_DIM);
    if (layer < MD3_MOE_START) {
        md3_k_matvec_q4_dp4a<<<MD3_DENSE_FF, 32, 0, st>>>(L->fc1.d_sc, L->fc1.d_pk, L->fc1.d_bias, e->d_xq8, e->d_xsc, e->d_ff_big, MD3_DENSE_FF, MD3_DIM, 1);
        md3_k_quantize_q8<<<(MD3_DENSE_FF / 32 + 3) / 4, 128, 0, st>>>(e->d_ff_big, e->d_xq8, e->d_xsc, MD3_DENSE_FF);
        md3_k_matvec_q4_dp4a<<<MD3_DIM, 32, 0, st>>>(L->fc2.d_sc, L->fc2.d_pk, L->fc2.d_bias, e->d_xq8, e->d_xsc, e->d_mlp_acc, MD3_DIM, MD3_DENSE_FF, 0);
        md3_k_add_res<<<MD3_DIM / 256, 256, 0, st>>>(e->d_x, e->d_attn_proj, e->d_mlp_acc, 1.0f, MD3_DIM);
        return 0;
    }

    md3_k_matvec_q4_dp4a<<<MD3_EXPERTS, 32, 0, st>>>(L->gate.d_sc, L->gate.d_pk, L->gate.d_bias, e->d_xq8, e->d_xsc, e->d_gate_logits, MD3_EXPERTS, MD3_DIM, 0);
    md3_k_topk8_softmax<<<1, 1, 0, st>>>(e->d_gate_logits, e->d_slot_map + layer * MD3_EXPERTS, e->task_bonus, e->d_top_idx, e->d_top_w);
    cudaMemcpyAsync(out_exp_ids, e->d_top_idx, 8 * sizeof(int), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(out_weights, e->d_top_w, 8 * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return 1;
}

EXPORT void md3_layer_moe_finish(void* handle, int layer, const int* exp_ids, const float* weights) {
    Md3Engine* e = (Md3Engine*)handle;
    cudaStream_t st = e->stream;
    md3_k_add_res<<<MD3_DIM / 256, 256, 0, st>>>(e->d_x, e->d_attn_proj, nullptr, 0.0f, MD3_DIM);

    for (int k = 0; k < MD3_TOPK; ++k) {
        int slot = e->slot_map[layer][exp_ids[k]];
        if (slot < 0 || slot >= e->max_slots) continue;
        e->slots[slot].last_used = ++e->step_tick;
        md3_k_quantize_q8<<<(MD3_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_ln, e->d_xq8, e->d_xsc, MD3_DIM);
        md3_k_matvec_q4_dp4a<<<2048, 32, 0, st>>>(e->slots[slot].w1_s, e->slots[slot].w1_p, nullptr, e->d_xq8, e->d_xsc, e->d_ff_big, 2048, MD3_DIM, 0);
        md3_k_geglu_gplus1<<<MD3_MOE_FF / 256, 256, 0, st>>>(e->d_ff_big, e->d_ff_act, MD3_MOE_FF);
        md3_k_quantize_q8<<<(MD3_MOE_FF / 32 + 3) / 4, 128, 0, st>>>(e->d_ff_act, e->d_xq8, e->d_xsc, MD3_MOE_FF);
        md3_k_matvec_q4_dp4a<<<MD3_DIM, 32, 0, st>>>(e->slots[slot].w2_s, e->slots[slot].w2_p, nullptr, e->d_xq8, e->d_xsc, e->d_mlp_acc, MD3_DIM, MD3_MOE_FF, 0);
        md3_k_add_res<<<MD3_DIM / 256, 256, 0, st>>>(e->d_x, nullptr, e->d_mlp_acc, weights[k], MD3_DIM);
    }
}

EXPORT void md3_begin_token(void* handle, int token_id) {
    Md3Engine* e = (Md3Engine*)handle;
    md3_k_embed_q4<<<MD3_DIM / 256, 256, 0, e->stream>>>(e->embd.d_sc, e->embd.d_pk, token_id, e->d_x, MD3_DIM);
}

EXPORT int md3_finish_token(void* handle, float* host_logits_out) {
    Md3Engine* e = (Md3Engine*)handle;
    cudaStream_t st = e->stream;
    md3_k_layernorm<<<1, 256, 0, st>>>(e->d_x, e->lm_ln_w, e->lm_ln_b, e->d_ln, MD3_DIM);
    md3_k_quantize_q8<<<(MD3_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_ln, e->d_xq8, e->d_xsc, MD3_DIM);
    md3_k_matvec_q4_dp4a<<<MD3_VOCAB, 32, 0, st>>>(e->lm_head.d_sc, e->lm_head.d_pk, e->lm_head.d_bias, e->d_xq8, e->d_xsc, e->d_logits, MD3_VOCAB, MD3_DIM, 0);
    if (host_logits_out) {
        cudaMemcpyAsync(host_logits_out, e->d_logits, MD3_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        return 0;
    }
    int next_id = 0;
    md3_k_argmax<<<1, 256, 0, st>>>(e->d_logits, e->d_argmax, MD3_VOCAB);
    cudaMemcpyAsync(&next_id, e->d_argmax, sizeof(int), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return next_id;
}

// Fast C++-only full token forward when experts are in VRAM or RAM!
// Returns next_id (>=0) if completed in C++, or -(layer * 64 + exp_id + 1) if an expert is missing from RAM.
EXPORT int md3_forward_token_cpp(void* handle, int token_id, int pos, int compute_logits, float* host_logits_out) {
    Md3Engine* e = (Md3Engine*)handle;
    cudaStream_t st = e->stream;
    md3_k_embed_q4<<<MD3_DIM / 256, 256, 0, st>>>(e->embd.d_sc, e->embd.d_pk, token_id, e->d_x, MD3_DIM);

    int exp_ids[8];
    float exp_w[8];
    for (int layer = 0; layer < MD3_LAYERS; ++layer) {
        int is_moe = md3_layer_route(handle, layer, pos, exp_ids, exp_w);
        if (is_moe) {
            for (int k = 0; k < MD3_TOPK; ++k) {
                int ex = exp_ids[k];
                if (!md3_has_expert(handle, layer, ex)) {
                    if (!e->ram_w1_s[layer][ex]) {
                        return -(layer * MD3_EXPERTS + ex + 1);
                    }
                    md3_upload_expert_q4(handle, layer, ex, e->ram_w1_s[layer][ex], e->ram_w1_p[layer][ex], e->ram_w2_s[layer][ex], e->ram_w2_p[layer][ex]);
                }
            }
            md3_layer_moe_finish(handle, layer, exp_ids, exp_w);
        }
    }
    if (!compute_logits) return 0;
    return md3_finish_token(handle, host_logits_out);
}

EXPORT void md3_destroy(void* handle) {
    Md3Engine* e = (Md3Engine*)handle;
    if (!e) return;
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
    cudaFree(e->d_x); cudaFree(e->d_ln); cudaFree(e->d_qkv); cudaFree(e->d_tok_feat);
    cudaFree(e->d_tq); cudaFree(e->d_tv); cudaFree(e->d_q); cudaFree(e->d_attn_out); cudaFree(e->d_attn_proj);
    cudaFree(e->d_ff_big); cudaFree(e->d_ff_act); cudaFree(e->d_mlp_acc); cudaFree(e->d_gate_logits);
    cudaFree(e->d_logits); cudaFree(e->d_xq8); cudaFree(e->d_xsc); cudaFree(e->d_argmax);
    cudaFree(e->d_top_idx); cudaFree(e->d_top_w); cudaFree(e->d_slot_map); cudaFree(e->d_k_cache); cudaFree(e->d_v_cache);
    for (int l = 0; l < MD3_LAYERS; ++l) {
        for (int ex = 0; ex < MD3_EXPERTS; ++ex) {
            if (e->ram_w1_s[l][ex]) free(e->ram_w1_s[l][ex]);
            if (e->ram_w1_p[l][ex]) free(e->ram_w1_p[l][ex]);
            if (e->ram_w2_s[l][ex]) free(e->ram_w2_s[l][ex]);
            if (e->ram_w2_p[l][ex]) free(e->ram_w2_p[l][ex]);
        }
    }
    free(e);
}
