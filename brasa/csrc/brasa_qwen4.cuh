// Native C++ CUDA Graph + __dp4a Inference Engine for Qwen4-35B-A3B
// Exact 40-layer 3:1 Hybrid (30 Gated DeltaNet + 10 Gated GQA + 4-Stream Hyper-Connections + PLE + 256-Expert MoE + Shared Expert)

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
static const int QW4_HC_LR = 256;
static const int QW4_LAYERS = 40;
static const int QW4_EXPERTS = 256;
static const int QW4_TOPK = 8;
static const int QW4_MOE_FF = 512;
static const int QW4_VOCAB = 248320;
static const int QW4_ROPE_DIM = 64;
#define QW4_ROPE_THETA 10000000.0f

typedef void (*Qw4MissingCb)(int layer, int exp_id);

struct Qw4Q4Mat {
    half* d_sc;
    uint8_t* d_pk;
    int out_f;
    int in_f;
};

struct Qw4HC {
    half* hc_norm;      // [8192] (zero-centered: 1 + w)
    Qw4Q4Mat down;      // [256, 8192]
    Qw4Q4Mat up;        // [8192, 256]
    Qw4Q4Mat inject;    // [4, 8192]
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

__device__ __forceinline__ float qw4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float qw4_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Grouped RMSNorm: n_groups groups of group_dim. If zero_centered=1, multiplies by (1.0f + w[i]).
__global__ void qw4_k_grouped_rmsnorm(
    const float* __restrict__ x, const half* __restrict__ w, float* __restrict__ out,
    int group_dim, int zero_centered
) {
    __shared__ float s_sq[32];
    int g = blockIdx.x;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* xg = x + g * group_dim;
    const half* wg = w + g * group_dim;
    float* og = out + g * group_dim;
    float sq = 0.0f;
    for (int i = tid; i < group_dim; i += blockDim.x) { float v = xg[i]; sq += v * v; }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float t = (lane < nw) ? s_sq[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffff, t, off);
        if (lane == 0) s_sq[0] = rsqrtf(t / (float)group_dim + 1e-6f);
    }
    __syncthreads();
    float inv = s_sq[0];
    for (int i = tid; i < group_dim; i += blockDim.x) {
        float wi = __half2float(wg[i]);
        if (zero_centered) wi += 1.0f;
        og[i] = xg[i] * inv * wi;
    }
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
    float* __restrict__ out, int out_f, int in_f, float scale
) {
    int row = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (row >= out_f) return;
    int ng = in_f >> 5;
    const half* r_sc = w_sc + (size_t)row * ng;
    const uint4* r_pk = (const uint4*)(w_pk + ((size_t)row * in_f >> 1));
    const int4* xv = (const int4*)x_q8;
    float sum = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        sum += qw4_dp4a_group(r_pk[g], xv[2 * g], xv[2 * g + 1], __half2float(r_sc[g]), x_sc[g]);
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    if (lane == 0) out[row] = sum * scale;
}

__global__ void qw4_k_silu_inplace(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = qw4_silu(x[i]);
}

__global__ void qw4_k_hc_mix_reduce(
    const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= QW4_DIM) return;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < QW4_HC; ++s) {
        int idx = s * QW4_DIM + d;
        acc += xn[idx] * qw4_sigmoid(gate[idx]);
    }
    mixed[d] = 0.25f * acc;
}

__global__ void qw4_k_hc_combine(
    float* __restrict__ res_hc, const float* __restrict__ inject, const float* __restrict__ block_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= QW4_HCDIM) return;
    int s = idx / QW4_DIM;
    int d = idx % QW4_DIM;
    float w = 2.0f * qw4_sigmoid(inject[s]);
    res_hc[idx] += w * block_out[d];
}

__global__ void qw4_k_init_res_hc(const float* __restrict__ emb, float* __restrict__ res_hc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < QW4_HCDIM) res_hc[idx] = emb[idx % QW4_DIM];
}

// PLE gate & conv1d (Layer 1)
__global__ void qw4_k_ple_gate(
    const float* __restrict__ key, const float* __restrict__ query,
    const float* __restrict__ val, float* __restrict__ gated
) {
    __shared__ float s_dot[32];
    int c = blockIdx.x; // 0..3
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float acc = 0.0f;
    for (int d = tid; d < QW4_DIM; d += blockDim.x) {
        acc += key[c * QW4_DIM + d] * query[c * QW4_DIM + d];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    if (lane == 0) s_dot[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float t = (lane < nw) ? s_dot[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffff, t, off);
        if (lane == 0) {
            float s = t * 0.0220970869f; // 1/sqrt(2048)
            float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s);
            s_dot[0] = qw4_sigmoid(signed_sqrt);
        }
    }
    __syncthreads();
    float g = s_dot[0];
    for (int d = tid; d < QW4_DIM; d += blockDim.x) {
        gated[c * QW4_DIM + d] = val[d] * g;
    }
}

__global__ void qw4_k_ple_conv_add(
    const float* __restrict__ normed, const float* __restrict__ gated,
    const half* __restrict__ conv_w, float* __restrict__ hist,
    const int* __restrict__ d_pos, float* __restrict__ res_hc
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= QW4_HCDIM) return;
    int pos = *d_pos;
    int cur = pos % 10;
    hist[cur * QW4_HCDIM + c] = normed[c];

    // Causal dw conv1d kernel=4, dilation=3: taps at pos-9, pos-6, pos-3, pos
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int tap_pos = pos - (3 - k) * 3;
        float v = (tap_pos >= 0) ? hist[(tap_pos % 10) * QW4_HCDIM + c] : 0.0f;
        acc += v * __half2float(conv_w[c * 4 + k]);
    }
    res_hc[c] += gated[c] + qw4_silu(acc);
}

// Linear Attention: causal depthwise conv1d (kernel=4) + SiLU
__global__ void qw4_k_lin_conv1d_silu(
    const float* __restrict__ qkv_in, const half* __restrict__ conv_w,
    float* __restrict__ conv_hist, const int* __restrict__ d_pos,
    float* __restrict__ qkv_out
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    int pos = *d_pos;
    int cur = pos % 4;
    conv_hist[cur * 8192 + c] = qkv_in[c];

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int tap_pos = pos - (3 - k);
        float v = (tap_pos >= 0) ? conv_hist[(tap_pos % 4) * 8192 + c] : 0.0f;
        acc += v * __half2float(conv_w[c * 4 + k]);
    }
    qkv_out[c] = qw4_silu(acc);
}

// Gated DeltaNet recurrent step: 32 blocks (1 per V-head), 128 threads (1 per V-dim)
__global__ void qw4_k_linear_attn_step(
    const float* __restrict__ qkv, const float* __restrict__ z,
    const float* __restrict__ ab, const half* __restrict__ a_log,
    const half* __restrict__ dt_bias, const half* __restrict__ norm_w,
    float* __restrict__ lin_state, float* __restrict__ out
) {
    __shared__ float sq[128], sk[128], s_sq[4];
    int h = blockIdx.x;     // 0..31
    int v = threadIdx.x;    // 0..127
    int kh = h >> 1;        // 0..15 (grouped repeat-interleave x2)
    int lane = v & 31, warp = v >> 5;

    // Load Q, K and L2-normalize across 128 dims
    float qv = qkv[kh * 128 + v];
    float kv = qkv[2048 + kh * 128 + v];
    float q2 = qv * qv, k2 = kv * kv;
    for (int off = 16; off > 0; off >>= 1) {
        q2 += __shfl_xor_sync(0xffffffff, q2, off);
        k2 += __shfl_xor_sync(0xffffffff, k2, off);
    }
    if (lane == 0) { s_sq[warp] = q2; }
    __syncthreads();
    if (warp == 0 && lane < 4) {
        float tq = s_sq[lane];
        for (int off = 2; off > 0; off >>= 1) tq += __shfl_xor_sync(0xf, tq, off);
        s_sq[0] = rsqrtf(tq + 1e-6f) * 0.0883883476f; // * (1 / sqrt(128))
    }
    __syncthreads();
    sq[v] = qv * s_sq[0];

    if (lane == 0) { s_sq[warp] = k2; }
    __syncthreads();
    if (warp == 0 && lane < 4) {
        float tk = s_sq[lane];
        for (int off = 2; off > 0; off >>= 1) tk += __shfl_xor_sync(0xf, tk, off);
        s_sq[0] = rsqrtf(tk + 1e-6f);
    }
    __syncthreads();
    sk[v] = kv * s_sq[0];
    __syncthreads();

    float a_val = ab[h];
    float b_val = ab[32 + h];
    float beta = qw4_sigmoid(b_val);
    float sp_arg = a_val + __half2float(dt_bias[h]);
    float softplus = (sp_arg > 20.0f) ? sp_arg : log1pf(expf(sp_arg));
    float decay = expf(-expf(__half2float(a_log[h])) * softplus);

    float* S = lin_state + h * 128 * 128; // [k, v]
    float kv_mem = 0.0f;
    for (int k = 0; k < 128; ++k) {
        float s_val = S[k * 128 + v] * decay;
        S[k * 128 + v] = s_val;
        kv_mem += s_val * sk[k];
    }
    float vv = qkv[4096 + h * 128 + v];
    float delta = (vv - kv_mem) * beta;

    float o_v = 0.0f;
    for (int k = 0; k < 128; ++k) {
        float s_val = S[k * 128 + v] + sk[k] * delta;
        S[k * 128 + v] = s_val;
        o_v += s_val * sq[k];
    }

    // RMSNorm(o_v, norm_w) * sigmoid(z) (norm_w is NOT zero-centered)
    float o2 = o_v * o_v;
    for (int off = 16; off > 0; off >>= 1) o2 += __shfl_xor_sync(0xffffffff, o2, off);
    if (lane == 0) s_sq[warp] = o2;
    __syncthreads();
    if (warp == 0 && lane < 4) {
        float to = s_sq[lane];
        for (int off = 2; off > 0; off >>= 1) to += __shfl_xor_sync(0xf, to, off);
        s_sq[0] = rsqrtf(to / 128.0f + 1e-6f);
    }
    __syncthreads();
    float norm_o = o_v * s_sq[0] * __half2float(norm_w[v]);
    out[h * 128 + v] = norm_o * qw4_sigmoid(z[h * 128 + v]);
}

// Full Attention: QK-RMSNorm (1+w), Partial RoPE (rotary_dim=64, theta=1e7), GQA (16 Q, 2 KV), Sigmoid output gate
__global__ void qw4_k_full_attn_step(
    const float* __restrict__ q_full, const float* __restrict__ k_in, const float* __restrict__ v_in,
    const half* __restrict__ q_norm_w, const half* __restrict__ k_norm_w,
    const int* __restrict__ d_pos, int max_seq, int layer_full_idx,
    half* __restrict__ k_cache, half* __restrict__ v_cache, float* __restrict__ out
) {
    __shared__ float s_qk[256], s_kk[256], s_red[8], s_logits[2048];
    int h = blockIdx.x;   // 0..15
    int d = threadIdx.x;  // 0..255
    int kv_h = h >> 3;    // 0..1
    int pos = *d_pos;
    int lane = d & 31, warp = d >> 5;

    // 1. Q RMSNorm (1 + w)
    float q_raw = q_full[h * 512 + d];
    float q_gate = q_full[h * 512 + 256 + d];
    float q2 = q_raw * q_raw;
    for (int off = 16; off > 0; off >>= 1) q2 += __shfl_xor_sync(0xffffffff, q2, off);
    if (lane == 0) s_red[warp] = q2;
    __syncthreads();
    if (warp == 0 && lane < 8) {
        float t = s_red[lane];
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xff, t, off);
        s_red[0] = rsqrtf(t / 256.0f + 1e-6f);
    }
    __syncthreads();
    float qv = q_raw * s_red[0] * (1.0f + __half2float(q_norm_w[d]));

    // 2. K RMSNorm (1 + w)
    float k_raw = k_in[kv_h * 256 + d];
    float k2 = k_raw * k_raw;
    for (int off = 16; off > 0; off >>= 1) k2 += __shfl_xor_sync(0xffffffff, k2, off);
    if (lane == 0) s_red[warp] = k2;
    __syncthreads();
    if (warp == 0 && lane < 8) {
        float t = s_red[lane];
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xff, t, off);
        s_red[0] = rsqrtf(t / 256.0f + 1e-6f);
    }
    __syncthreads();
    float kv = k_raw * s_red[0] * (1.0f + __half2float(k_norm_w[d]));

    // 3. Partial RoPE on first 64 dims (half-split rotate_half: d=0..31 paired with d+32)
    s_qk[d] = qv;
    s_kk[d] = kv;
    __syncthreads();
    if (d < QW4_ROPE_DIM) {
        int half_r = QW4_ROPE_DIM >> 1; // 32
        int pair_i = d % half_r;
        float inv_freq = 1.0f / powf(QW4_ROPE_THETA, (float)(2 * pair_i) / (float)QW4_ROPE_DIM);
        float angle = (float)pos * inv_freq;
        float c = cosf(angle), s = sinf(angle);
        int partner = (d < half_r) ? (d + half_r) : (d - half_r);
        float sign = (d < half_r) ? -1.0f : 1.0f;
        qv = s_qk[d] * c + sign * s_qk[partner] * s;
        kv = s_kk[d] * c + sign * s_kk[partner] * s;
    }
    __syncthreads();

    if ((h & 7) == 0 && pos < max_seq) {
        size_t off = ((size_t)layer_full_idx * max_seq + pos) * 512 + kv_h * 256 + d;
        k_cache[off] = __float2half(kv);
        v_cache[off] = __float2half(v_in[kv_h * 256 + d]);
    }
    __syncthreads();

    int seq_end = (pos < max_seq) ? (pos + 1) : max_seq;
    float mx = -1e30f;
    for (int t = d; t < seq_end; t += 256) {
        s_logits[t] = 0.0f;
    }
    __syncthreads();
    for (int t = 0; t < seq_end; ++t) {
        size_t off = ((size_t)layer_full_idx * max_seq + t) * 512 + kv_h * 256;
        float kd = (t == pos) ? kv : __half2float(k_cache[off + d]);
        float prod = qv * kd * 0.0625f; // 1/sqrt(256)
        for (int o = 16; o > 0; o >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, o);
        if (lane == 0) s_red[warp] = prod;
        __syncthreads();
        if (warp == 0 && lane < 8) {
            float s = s_red[lane];
            for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xff, s, o);
            if (lane == 0) { s_logits[t] = s; }
        }
        __syncthreads();
    }
    for (int t = d; t < seq_end; t += 256) mx = fmaxf(mx, s_logits[t]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    if (warp == 0 && lane < 8) {
        float m = s_red[lane];
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xff, m, o));
        s_red[0] = m;
    }
    __syncthreads();
    float g_mx = s_red[0];

    float l_sum = 0.0f;
    for (int t = d; t < seq_end; t += 256) {
        float e = expf(s_logits[t] - g_mx);
        s_logits[t] = e;
        l_sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) l_sum += __shfl_xor_sync(0xffffffff, l_sum, o);
    if (lane == 0) s_red[warp] = l_sum;
    __syncthreads();
    if (warp == 0 && lane < 8) {
        float ls = s_red[lane];
        for (int o = 4; o > 0; o >>= 1) ls += __shfl_xor_sync(0xff, ls, o);
        s_red[0] = ls;
    }
    __syncthreads();
    float inv_sum = 1.0f / fmaxf(s_red[0], 1e-9f);

    float acc = 0.0f;
    for (int t = 0; t < seq_end; ++t) {
        size_t off = ((size_t)layer_full_idx * max_seq + t) * 512 + kv_h * 256;
        float vv = (t == pos) ? v_in[kv_h * 256 + d] : __half2float(v_cache[off + d]);
        acc += (s_logits[t] * inv_sum) * vv;
    }
    out[h * 256 + d] = acc * qw4_sigmoid(q_gate);
}

// Router: softmax over all 256 logits, pick Top-8, renormalize Top-8 to sum=1
__global__ void qw4_k_topk8_softmax(
    const float* __restrict__ logits, const int* __restrict__ slot_row, const float* __restrict__ d_bonus,
    int* __restrict__ top_idx, float* __restrict__ top_w, int* __restrict__ miss_flag
) {
    if (threadIdx.x != 0) return;
    float mx = logits[0];
    for (int e = 1; e < QW4_EXPERTS; ++e) mx = fmaxf(mx, logits[e]);
    float p[QW4_EXPERTS], psum = 0.0f;
    for (int e = 0; e < QW4_EXPERTS; ++e) { p[e] = expf(logits[e] - mx); psum += p[e]; }
    float inv = 1.0f / fmaxf(psum, 1e-9f);

    float bonus = *d_bonus;
    float vals[8], probs[8];
    int idxs[8];
    for (int k = 0; k < 8; ++k) { vals[k] = -1e30f; probs[k] = 0.0f; idxs[k] = 0; }
    for (int e = 0; e < QW4_EXPERTS; ++e) {
        float pr = p[e] * inv;
        float sc = pr + ((bonus > 0.0f && slot_row && slot_row[e] >= 0) ? bonus : 0.0f);
        int mk = 0;
        for (int k = 1; k < 8; ++k) if (vals[k] < vals[mk]) mk = k;
        if (sc > vals[mk]) { vals[mk] = sc; probs[mk] = pr; idxs[mk] = e; }
    }
    float tsum = 0.0f;
    for (int k = 0; k < 8; ++k) tsum += probs[k];
    float tinv = 1.0f / fmaxf(tsum, 1e-9f);
    for (int k = 0; k < 8; ++k) {
        top_idx[k] = idxs[k];
        top_w[k] = probs[k] * tinv;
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

    int ng = QW4_DIM >> 5;
    const half* gs = slots[slot].w1_s + (size_t)row * ng;
    const uint4* gp = (const uint4*)(slots[slot].w1_p + ((size_t)row * QW4_DIM >> 1));
    const half* us = slots[slot].w1_s + (size_t)(row + QW4_MOE_FF) * ng;
    const uint4* up = (const uint4*)(slots[slot].w1_p + ((size_t)(row + QW4_MOE_FF) * QW4_DIM >> 1));
    const int4* xv = (const int4*)x_q8;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        float asc = x_sc[g];
        g_acc += qw4_dp4a_group(gp[g], xv[2 * g], xv[2 * g + 1], __half2float(gs[g]), asc);
        u_acc += qw4_dp4a_group(up[g], xv[2 * g], xv[2 * g + 1], __half2float(us[g]), asc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_xor_sync(0xffffffff, g_acc, off);
        u_acc += __shfl_xor_sync(0xffffffff, u_acc, off);
    }
    if (lane == 0) ff_act[k * QW4_MOE_FF + row] = qw4_silu(g_acc) * u_acc;
}

__global__ void qw4_k_moe_down_out(
    const Qw4ExpertSlot* __restrict__ slots, const int* __restrict__ slot_row,
    const int* __restrict__ top_idx, const float* __restrict__ top_w,
    const int8_t* __restrict__ ff_q8, const float* __restrict__ ff_sc,
    float* __restrict__ out
) {
    int row = blockIdx.x; // 0..2047
    int lane = threadIdx.x & 31;
    if (row >= QW4_DIM) return;
    int ng = QW4_MOE_FF >> 5;
    float total = 0.0f;
    for (int k = 0; k < QW4_TOPK; ++k) {
        int slot = slot_row[top_idx[k]];
        if (slot < 0) continue;
        const half* ws = slots[slot].w2_s + (size_t)row * ng;
        const uint4* wp = (const uint4*)(slots[slot].w2_p + ((size_t)row * QW4_MOE_FF >> 1));
        const int4* xv = (const int4*)(ff_q8 + k * QW4_MOE_FF);
        const float* xsc = ff_sc + k * ng;
        float acc = 0.0f;
        for (int g = lane; g < ng; g += 32)
            acc += qw4_dp4a_group(wp[g], xv[2 * g], xv[2 * g + 1], __half2float(ws[g]), xsc[g]);
        total += acc * top_w[k];
    }
    for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffff, total, off);
    if (lane == 0) out[row] = total;
}

__global__ void qw4_k_shared_swiglu(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = qw4_silu(g[i]) * u[i];
}

__global__ void qw4_k_shared_gate_add(
    const float* __restrict__ mixed, const half* __restrict__ sh_router,
    const float* __restrict__ sh_out, float* __restrict__ mlp_out
) {
    __shared__ float s_dot[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float acc = 0.0f;
    for (int i = tid; i < QW4_DIM; i += blockDim.x) acc += mixed[i] * __half2float(sh_router[i]);
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    if (lane == 0) s_dot[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float t = (lane < nw) ? s_dot[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffff, t, off);
        if (lane == 0) s_dot[0] = qw4_sigmoid(t);
    }
    __syncthreads();
    float g = s_dot[0];
    for (int i = tid; i < QW4_DIM; i += blockDim.x) mlp_out[i] += g * sh_out[i];
}

__global__ void qw4_k_argmax(const float* __restrict__ logits, int* __restrict__ out_id, int n) {
    __shared__ float sv[32];
    __shared__ int si[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bv, off);
        int oi = __shfl_xor_sync(0xffffffff, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float v = (lane < nw) ? sv[lane] : -1e30f;
        int idx = (lane < nw) ? si[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, v, off);
            int oi = __shfl_xor_sync(0xffffffff, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) *out_id = idx;
    }
}

struct Qw4Layer {
    int is_full_attn;
    Qw4HC attn_hc;
    Qw4HC mlp_hc;
    // Linear attn
    Qw4Q4Mat lin_qkv, lin_z, lin_a, lin_b, lin_out;
    half *lin_conv1d, *lin_alog, *lin_dtbias, *lin_norm;
    float *d_lin_state, *d_conv_state;
    // Full attn
    Qw4Q4Mat attn_q, attn_k, attn_v, attn_o;
    half *q_norm, *k_norm;
    // MoE + Shared
    Qw4Q4Mat gate, sh_gate, sh_up, sh_down;
    half* sh_router;
};

struct Qw4Engine {
    cudaStream_t stream;
    cudaGraphExec_t graph_greedy_exec;
    int max_seq;
    int max_slots;
    uint64_t step_tick;
    Qw4MissingCb missing_cb;

    Qw4Layer layers[QW4_LAYERS];
    Qw4HC final_hc;
    Qw4Q4Mat lm_head;

    // PLE (Layer 1)
    Qw4Q4Mat ple_key, ple_val;
    half *ple_norm_k, *ple_norm_q, *ple_norm_c, *ple_conv1d;
    float *d_ple_emb, *d_ple_k, *d_ple_q, *d_ple_v, *d_ple_gated, *d_ple_normed, *d_ple_hist;

    Qw4ExpertSlot* slots;
    Qw4ExpertSlot* d_slots;
    int slot_map[QW4_LAYERS][QW4_EXPERTS];
    int* d_slot_map;

    uint16_t* ram_w1_s[QW4_LAYERS][QW4_EXPERTS];
    uint8_t*  ram_w1_p[QW4_LAYERS][QW4_EXPERTS];
    uint16_t* ram_w2_s[QW4_LAYERS][QW4_EXPERTS];
    uint8_t*  ram_w2_p[QW4_LAYERS][QW4_EXPERTS];

    float *d_res_hc, *d_xn, *d_hc_lo, *d_hc_gate, *d_mixed, *d_hc_inj;
    int8_t* d_xq8;
    float* d_xsc;
    float *d_qkv, *d_qkv_c, *d_z, *d_ab, *d_attn_out, *d_block_out;
    float *d_sh_g, *d_sh_u, *d_sh_out;
    float *d_gate_logits, *d_top_w, *d_ff_act, *d_logits;
    int *d_top_idx, *d_pos, *d_argmax, *d_miss_flag, *d_recent_ids;
    float* d_task_bonus;
    float task_bonus_host;
    int recent_hist[32];
    int recent_cnt;
    half *d_k_cache, *d_v_cache;
};

static void qw4_alloc_q4(Qw4Q4Mat* m, const void* sc, const void* pk, int out_f, int in_f) {
    m->out_f = out_f; m->in_f = in_f;
    size_t sc_b = ((size_t)out_f * in_f / 32) * sizeof(half);
    size_t pk_b = ((size_t)out_f * in_f) / 2;
    cudaMalloc(&m->d_sc, sc_b);
    cudaMalloc(&m->d_pk, pk_b);
    cudaMemcpy(m->d_sc, sc, sc_b, cudaMemcpyHostToDevice);
    cudaMemcpy(m->d_pk, pk, pk_b, cudaMemcpyHostToDevice);
}

static void qw4_alloc_f16(half** dst, const void* w, int n) {
    cudaMalloc(dst, (size_t)n * sizeof(half));
    cudaMemcpy(*dst, w, (size_t)n * sizeof(half), cudaMemcpyHostToDevice);
}

EXPORT void* qw4_create(int max_seq, int max_slots) {
    Qw4Engine* e = (Qw4Engine*)calloc(1, sizeof(Qw4Engine));
    e->max_seq = max_seq;
    e->max_slots = max_slots > 0 ? max_slots : 500;
    cudaStreamCreate(&e->stream);

    for (int l = 0; l < QW4_LAYERS; ++l) {
        e->layers[l].is_full_attn = ((l + 1) % 4 == 0) ? 1 : 0;
        if (!e->layers[l].is_full_attn) {
            cudaMalloc(&e->layers[l].d_lin_state, 32 * 128 * 128 * sizeof(float));
            cudaMemset(e->layers[l].d_lin_state, 0, 32 * 128 * 128 * sizeof(float));
            cudaMalloc(&e->layers[l].d_conv_state, 4 * 8192 * sizeof(float));
            cudaMemset(e->layers[l].d_conv_state, 0, 4 * 8192 * sizeof(float));
        }
        for (int x = 0; x < QW4_EXPERTS; ++x) e->slot_map[l][x] = -1;
    }

    e->slots = (Qw4ExpertSlot*)calloc(e->max_slots, sizeof(Qw4ExpertSlot));
    for (int i = 0; i < e->max_slots; ++i) {
        e->slots[i].layer = -1; e->slots[i].exp_id = -1;
        cudaMalloc(&e->slots[i].w1_s, (1024 * 2048 / 32) * sizeof(half));
        cudaMalloc(&e->slots[i].w1_p, 1024 * 2048 / 2);
        cudaMalloc(&e->slots[i].w2_s, (2048 * 512 / 32) * sizeof(half));
        cudaMalloc(&e->slots[i].w2_p, 2048 * 512 / 2);
    }
    cudaMalloc(&e->d_slots, e->max_slots * sizeof(Qw4ExpertSlot));
    cudaMemcpy(e->d_slots, e->slots, e->max_slots * sizeof(Qw4ExpertSlot), cudaMemcpyHostToDevice);
    cudaMalloc(&e->d_slot_map, QW4_LAYERS * QW4_EXPERTS * sizeof(int));
    cudaMemcpy(e->d_slot_map, e->slot_map, QW4_LAYERS * QW4_EXPERTS * sizeof(int), cudaMemcpyHostToDevice);

    cudaMalloc(&e->d_res_hc, QW4_HCDIM * sizeof(float));
    cudaMalloc(&e->d_xn, QW4_HCDIM * sizeof(float));
    cudaMalloc(&e->d_hc_lo, QW4_HC_LR * sizeof(float));
    cudaMalloc(&e->d_hc_gate, QW4_HCDIM * sizeof(float));
    cudaMalloc(&e->d_mixed, QW4_DIM * sizeof(float));
    cudaMalloc(&e->d_hc_inj, QW4_HC * sizeof(float));

    cudaMalloc(&e->d_xq8, QW4_HCDIM);
    cudaMalloc(&e->d_xsc, (QW4_HCDIM / 32) * sizeof(float));

    cudaMalloc(&e->d_qkv, 8192 * sizeof(float));
    cudaMalloc(&e->d_qkv_c, 8192 * sizeof(float));
    cudaMalloc(&e->d_z, 4096 * sizeof(float));
    cudaMalloc(&e->d_ab, 64 * sizeof(float));
    cudaMalloc(&e->d_attn_out, 4096 * sizeof(float));
    cudaMalloc(&e->d_block_out, QW4_DIM * sizeof(float));

    cudaMalloc(&e->d_sh_g, QW4_MOE_FF * sizeof(float));
    cudaMalloc(&e->d_sh_u, QW4_MOE_FF * sizeof(float));
    cudaMalloc(&e->d_sh_out, QW4_DIM * sizeof(float));

    cudaMalloc(&e->d_ple_emb, QW4_DIM * sizeof(float));
    cudaMalloc(&e->d_ple_k, QW4_HCDIM * sizeof(float));
    cudaMalloc(&e->d_ple_q, QW4_HCDIM * sizeof(float));
    cudaMalloc(&e->d_ple_v, QW4_DIM * sizeof(float));
    cudaMalloc(&e->d_ple_gated, QW4_HCDIM * sizeof(float));
    cudaMalloc(&e->d_ple_normed, QW4_HCDIM * sizeof(float));
    cudaMalloc(&e->d_ple_hist, 10 * QW4_HCDIM * sizeof(float));
    cudaMemset(e->d_ple_hist, 0, 10 * QW4_HCDIM * sizeof(float));

    cudaMalloc(&e->d_gate_logits, QW4_EXPERTS * sizeof(float));
    cudaMalloc(&e->d_top_idx, QW4_TOPK * sizeof(int));
    cudaMalloc(&e->d_top_w, QW4_TOPK * sizeof(float));
    cudaMalloc(&e->d_ff_act, QW4_TOPK * QW4_MOE_FF * sizeof(float));
    cudaMalloc(&e->d_logits, QW4_VOCAB * sizeof(float));
    cudaMalloc(&e->d_pos, sizeof(int));
    cudaMalloc(&e->d_argmax, sizeof(int));
    cudaMalloc(&e->d_miss_flag, sizeof(int));
    cudaMalloc(&e->d_recent_ids, 32 * sizeof(int));
    cudaMemset(e->d_recent_ids, 0, 32 * sizeof(int));
    cudaMalloc(&e->d_task_bonus, sizeof(float));
    float zero = 0.0f;
    cudaMemcpy(e->d_task_bonus, &zero, sizeof(float), cudaMemcpyHostToDevice);

    size_t kv_sz = (size_t)10 * max_seq * 512 * sizeof(half);
    cudaMalloc(&e->d_k_cache, kv_sz);
    cudaMalloc(&e->d_v_cache, kv_sz);
    return e;
}

EXPORT void qw4_set_missing_cb(void* handle, Qw4MissingCb cb) {
    ((Qw4Engine*)handle)->missing_cb = cb;
}

EXPORT void qw4_set_task_bonus(void* handle, float bonus) {
    Qw4Engine* e = (Qw4Engine*)handle;
    e->task_bonus_host = bonus;
    cudaMemcpy(e->d_task_bonus, &bonus, sizeof(float), cudaMemcpyHostToDevice);
}

// kind:
// 0=lm_head, 1=lin_qkv, 2=lin_z, 3=lin_a, 4=lin_b, 5=lin_out,
// 6=attn_q, 7=attn_k, 8=attn_v, 9=attn_o, 10=gate,
// 11=sh_gate, 12=sh_up, 13=sh_down,
// 20=attn_hc_down, 21=attn_hc_up, 22=attn_hc_inj,
// 23=mlp_hc_down,  24=mlp_hc_up,  25=mlp_hc_inj,
// 26=final_hc_down, 27=final_hc_up,
// 30=ple_key, 31=ple_val
EXPORT void qw4_set_q4_mat(void* handle, int kind, int layer, const void* sc, const void* pk, int out_f, int in_f) {
    Qw4Engine* e = (Qw4Engine*)handle;
    Qw4Layer* L = &e->layers[layer >= 0 && layer < QW4_LAYERS ? layer : 0];
    Qw4Q4Mat* dst = nullptr;
    switch (kind) {
        case 0: dst = &e->lm_head; break;
        case 1: dst = &L->lin_qkv; break;
        case 2: dst = &L->lin_z; break;
        case 3: dst = &L->lin_a; break;
        case 4: dst = &L->lin_b; break;
        case 5: dst = &L->lin_out; break;
        case 6: dst = &L->attn_q; break;
        case 7: dst = &L->attn_k; break;
        case 8: dst = &L->attn_v; break;
        case 9: dst = &L->attn_o; break;
        case 10: dst = &L->gate; break;
        case 11: dst = &L->sh_gate; break;
        case 12: dst = &L->sh_up; break;
        case 13: dst = &L->sh_down; break;
        case 20: dst = &L->attn_hc.down; break;
        case 21: dst = &L->attn_hc.up; break;
        case 22: dst = &L->attn_hc.inject; break;
        case 23: dst = &L->mlp_hc.down; break;
        case 24: dst = &L->mlp_hc.up; break;
        case 25: dst = &L->mlp_hc.inject; break;
        case 26: dst = &e->final_hc.down; break;
        case 27: dst = &e->final_hc.up; break;
        case 30: dst = &e->ple_key; break;
        case 31: dst = &e->ple_val; break;
        default: break;
    }
    if (dst) qw4_alloc_q4(dst, sc, pk, out_f, in_f);
}

// kind:
// 0=final_hc_norm, 1=attn_hc_norm, 2=lin_alog, 3=lin_dtbias, 4=lin_norm, 5=lin_conv1d,
// 6=q_norm, 7=k_norm, 8=mlp_hc_norm, 9=sh_router,
// 10=ple_norm_k, 11=ple_norm_q, 12=ple_norm_c, 13=ple_conv1d
EXPORT void qw4_set_f16_vec(void* handle, int kind, int layer, const void* w, int n) {
    Qw4Engine* e = (Qw4Engine*)handle;
    Qw4Layer* L = &e->layers[layer >= 0 && layer < QW4_LAYERS ? layer : 0];
    half** dst = nullptr;
    switch (kind) {
        case 0: dst = &e->final_hc.hc_norm; break;
        case 1: dst = &L->attn_hc.hc_norm; break;
        case 2: dst = &L->lin_alog; break;
        case 3: dst = &L->lin_dtbias; break;
        case 4: dst = &L->lin_norm; break;
        case 5: dst = &L->lin_conv1d; break;
        case 6: dst = &L->q_norm; break;
        case 7: dst = &L->k_norm; break;
        case 8: dst = &L->mlp_hc.hc_norm; break;
        case 9: dst = &L->sh_router; break;
        case 10: dst = &e->ple_norm_k; break;
        case 11: dst = &e->ple_norm_q; break;
        case 12: dst = &e->ple_norm_c; break;
        case 13: dst = &e->ple_conv1d; break;
        default: break;
    }
    if (dst) qw4_alloc_f16(dst, w, n);
}

EXPORT void qw4_register_ram_expert(
    void* handle, int layer, int exp_id,
    const void* w1_sc, const void* w1_pk, const void* w2_sc, const void* w2_pk
) {
    Qw4Engine* e = (Qw4Engine*)handle;
    if (layer < 0 || layer >= QW4_LAYERS || exp_id < 0 || exp_id >= QW4_EXPERTS) return;
    if (e->ram_w1_s[layer][exp_id]) return;
    size_t w1s_b = (1024 * 2048 / 32) * sizeof(uint16_t);
    size_t w1p_b = 1024 * 2048 / 2;
    size_t w2s_b = (2048 * 512 / 32) * sizeof(uint16_t);
    size_t w2p_b = 2048 * 512 / 2;
    e->ram_w1_s[layer][exp_id] = (uint16_t*)malloc(w1s_b); memcpy(e->ram_w1_s[layer][exp_id], w1_sc, w1s_b);
    e->ram_w1_p[layer][exp_id] = (uint8_t*)malloc(w1p_b);  memcpy(e->ram_w1_p[layer][exp_id], w1_pk, w1p_b);
    e->ram_w2_s[layer][exp_id] = (uint16_t*)malloc(w2s_b); memcpy(e->ram_w2_s[layer][exp_id], w2_sc, w2s_b);
    e->ram_w2_p[layer][exp_id] = (uint8_t*)malloc(w2p_b);  memcpy(e->ram_w2_p[layer][exp_id], w2_pk, w2p_b);
}

EXPORT int qw4_upload_expert_q4(
    void* handle, int layer, int exp_id,
    const void* w1_sc, const void* w1_pk, const void* w2_sc, const void* w2_pk
) {
    Qw4Engine* e = (Qw4Engine*)handle;
    int slot = e->slot_map[layer][exp_id];
    if (slot >= 0) {
        e->slots[slot].last_used = ++e->step_tick;
        return slot;
    }
    for (int i = 0; i < e->max_slots; ++i) {
        if (e->slots[i].layer < 0) { slot = i; break; }
    }
    if (slot < 0) {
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

static void qw4_run_hc_mix(Qw4Engine* e, Qw4HC* hc, cudaStream_t st) {
    qw4_k_grouped_rmsnorm<<<QW4_HC, 256, 0, st>>>(e->d_res_hc, hc->hc_norm, e->d_xn, QW4_DIM, 1);
    qw4_k_quantize_q8<<<(QW4_HCDIM / 32 + 3) / 4, 128, 0, st>>>(e->d_xn, e->d_xq8, e->d_xsc, QW4_HCDIM);
    qw4_k_matvec_q4_dp4a<<<QW4_HC_LR, 32, 0, st>>>(hc->down.d_sc, hc->down.d_pk, e->d_xq8, e->d_xsc, e->d_hc_lo, QW4_HC_LR, QW4_HCDIM, 0.25f);
    qw4_k_silu_inplace<<<1, QW4_HC_LR, 0, st>>>(e->d_hc_lo, QW4_HC_LR);
    qw4_k_quantize_q8<<<(QW4_HC_LR / 32 + 3) / 4, 128, 0, st>>>(e->d_hc_lo, e->d_xq8, e->d_xsc, QW4_HC_LR);
    qw4_k_matvec_q4_dp4a<<<QW4_HCDIM, 32, 0, st>>>(hc->up.d_sc, hc->up.d_pk, e->d_xq8, e->d_xsc, e->d_hc_gate, QW4_HCDIM, QW4_HC_LR, 1.0f);
    qw4_k_hc_mix_reduce<<<QW4_DIM / 256, 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_mixed);
}

static void qw4_run_hc_combine(Qw4Engine* e, Qw4HC* hc, cudaStream_t st) {
    qw4_k_quantize_q8<<<(QW4_HCDIM / 32 + 3) / 4, 128, 0, st>>>(e->d_xn, e->d_xq8, e->d_xsc, QW4_HCDIM);
    qw4_k_matvec_q4_dp4a<<<QW4_HC, 32, 0, st>>>(hc->inject.d_sc, hc->inject.d_pk, e->d_xq8, e->d_xsc, e->d_hc_inj, QW4_HC, QW4_HCDIM, 0.25f);
    qw4_k_hc_combine<<<QW4_HCDIM / 256, 256, 0, st>>>(e->d_res_hc, e->d_hc_inj, e->d_block_out);
}

static void qw4_run_ple(Qw4Engine* e, cudaStream_t st) {
    qw4_k_quantize_q8<<<(QW4_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_ple_emb, e->d_xq8, e->d_xsc, QW4_DIM);
    qw4_k_matvec_q4_dp4a<<<QW4_HCDIM, 32, 0, st>>>(e->ple_key.d_sc, e->ple_key.d_pk, e->d_xq8, e->d_xsc, e->d_ple_k, QW4_HCDIM, QW4_DIM, 1.0f);
    qw4_k_matvec_q4_dp4a<<<QW4_DIM, 32, 0, st>>>(e->ple_val.d_sc, e->ple_val.d_pk, e->d_xq8, e->d_xsc, e->d_ple_v, QW4_DIM, QW4_DIM, 1.0f);
    qw4_k_grouped_rmsnorm<<<QW4_HC, 256, 0, st>>>(e->d_ple_k, e->ple_norm_k, e->d_ple_k, QW4_DIM, 1);
    qw4_k_grouped_rmsnorm<<<QW4_HC, 256, 0, st>>>(e->d_res_hc, e->ple_norm_q, e->d_ple_q, QW4_DIM, 1);
    qw4_k_ple_gate<<<QW4_HC, 256, 0, st>>>(e->d_ple_k, e->d_ple_q, e->d_ple_v, e->d_ple_gated);
    qw4_k_grouped_rmsnorm<<<QW4_HC, 256, 0, st>>>(e->d_ple_gated, e->ple_norm_c, e->d_ple_normed, QW4_DIM, 1);
    qw4_k_ple_conv_add<<<QW4_HCDIM / 256, 256, 0, st>>>(e->d_ple_normed, e->d_ple_gated, e->ple_conv1d, e->d_ple_hist, e->d_pos, e->d_res_hc);
}

static void qw4_run_layer_attn(Qw4Engine* e, int l, int full_idx, cudaStream_t st) {
    Qw4Layer* L = &e->layers[l];
    qw4_run_hc_mix(e, &L->attn_hc, st);
    qw4_k_quantize_q8<<<(QW4_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_mixed, e->d_xq8, e->d_xsc, QW4_DIM);
    if (!L->is_full_attn) {
        qw4_k_matvec_q4_dp4a<<<8192, 32, 0, st>>>(L->lin_qkv.d_sc, L->lin_qkv.d_pk, e->d_xq8, e->d_xsc, e->d_qkv, 8192, QW4_DIM, 1.0f);
        qw4_k_matvec_q4_dp4a<<<4096, 32, 0, st>>>(L->lin_z.d_sc, L->lin_z.d_pk, e->d_xq8, e->d_xsc, e->d_z, 4096, QW4_DIM, 1.0f);
        qw4_k_matvec_q4_dp4a<<<32, 32, 0, st>>>(L->lin_a.d_sc, L->lin_a.d_pk, e->d_xq8, e->d_xsc, e->d_ab, 32, QW4_DIM, 1.0f);
        qw4_k_matvec_q4_dp4a<<<32, 32, 0, st>>>(L->lin_b.d_sc, L->lin_b.d_pk, e->d_xq8, e->d_xsc, e->d_ab + 32, 32, QW4_DIM, 1.0f);
        qw4_k_lin_conv1d_silu<<<8192 / 256, 256, 0, st>>>(e->d_qkv, L->lin_conv1d, L->d_conv_state, e->d_pos, e->d_qkv_c);
        qw4_k_linear_attn_step<<<32, 128, 0, st>>>(e->d_qkv_c, e->d_z, e->d_ab, L->lin_alog, L->lin_dtbias, L->lin_norm, L->d_lin_state, e->d_attn_out);
        qw4_k_quantize_q8<<<(4096 / 32 + 3) / 4, 128, 0, st>>>(e->d_attn_out, e->d_xq8, e->d_xsc, 4096);
        qw4_k_matvec_q4_dp4a<<<QW4_DIM, 32, 0, st>>>(L->lin_out.d_sc, L->lin_out.d_pk, e->d_xq8, e->d_xsc, e->d_block_out, QW4_DIM, 4096, 1.0f);
    } else {
        qw4_k_matvec_q4_dp4a<<<8192, 32, 0, st>>>(L->attn_q.d_sc, L->attn_q.d_pk, e->d_xq8, e->d_xsc, e->d_qkv, 8192, QW4_DIM, 1.0f);
        qw4_k_matvec_q4_dp4a<<<512, 32, 0, st>>>(L->attn_k.d_sc, L->attn_k.d_pk, e->d_xq8, e->d_xsc, e->d_qkv_c, 512, QW4_DIM, 1.0f);
        qw4_k_matvec_q4_dp4a<<<512, 32, 0, st>>>(L->attn_v.d_sc, L->attn_v.d_pk, e->d_xq8, e->d_xsc, e->d_qkv_c + 512, 512, QW4_DIM, 1.0f);
        qw4_k_full_attn_step<<<16, 256, 0, st>>>(e->d_qkv, e->d_qkv_c, e->d_qkv_c + 512, L->q_norm, L->k_norm, e->d_pos, e->max_seq, full_idx, e->d_k_cache, e->d_v_cache, e->d_attn_out);
        qw4_k_quantize_q8<<<(4096 / 32 + 3) / 4, 128, 0, st>>>(e->d_attn_out, e->d_xq8, e->d_xsc, 4096);
        qw4_k_matvec_q4_dp4a<<<QW4_DIM, 32, 0, st>>>(L->attn_o.d_sc, L->attn_o.d_pk, e->d_xq8, e->d_xsc, e->d_block_out, QW4_DIM, 4096, 1.0f);
    }
    qw4_run_hc_combine(e, &L->attn_hc, st);
}

static void qw4_run_layer_mlp_route(Qw4Engine* e, int l, cudaStream_t st) {
    Qw4Layer* L = &e->layers[l];
    qw4_run_hc_mix(e, &L->mlp_hc, st);
    qw4_k_quantize_q8<<<(QW4_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_mixed, e->d_xq8, e->d_xsc, QW4_DIM);
    const int* slot_row = e->d_slot_map + l * QW4_EXPERTS;
    qw4_k_matvec_q4_dp4a<<<QW4_EXPERTS, 32, 0, st>>>(L->gate.d_sc, L->gate.d_pk, e->d_xq8, e->d_xsc, e->d_gate_logits, QW4_EXPERTS, QW4_DIM, 1.0f);
    qw4_k_topk8_softmax<<<1, 1, 0, st>>>(e->d_gate_logits, slot_row, e->d_task_bonus, e->d_top_idx, e->d_top_w, e->d_miss_flag);
}

static void qw4_run_layer_mlp_finish(Qw4Engine* e, int l, cudaStream_t st) {
    Qw4Layer* L = &e->layers[l];
    const int* slot_row = e->d_slot_map + l * QW4_EXPERTS;
    qw4_k_quantize_q8<<<(QW4_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_mixed, e->d_xq8, e->d_xsc, QW4_DIM);
    qw4_k_moe_up_swiglu<<<dim3(QW4_MOE_FF, QW4_TOPK), 32, 0, st>>>(e->d_slots, slot_row, e->d_top_idx, e->d_xq8, e->d_xsc, e->d_ff_act);
    // Shared expert
    qw4_k_matvec_q4_dp4a<<<QW4_MOE_FF, 32, 0, st>>>(L->sh_gate.d_sc, L->sh_gate.d_pk, e->d_xq8, e->d_xsc, e->d_sh_g, QW4_MOE_FF, QW4_DIM, 1.0f);
    qw4_k_matvec_q4_dp4a<<<QW4_MOE_FF, 32, 0, st>>>(L->sh_up.d_sc, L->sh_up.d_pk, e->d_xq8, e->d_xsc, e->d_sh_u, QW4_MOE_FF, QW4_DIM, 1.0f);
    qw4_k_shared_swiglu<<<QW4_MOE_FF / 256, 256, 0, st>>>(e->d_sh_g, e->d_sh_u, e->d_sh_g, QW4_MOE_FF);
    qw4_k_quantize_q8<<<(QW4_MOE_FF / 32 + 3) / 4, 128, 0, st>>>(e->d_sh_g, e->d_xq8, e->d_xsc, QW4_MOE_FF);
    qw4_k_matvec_q4_dp4a<<<QW4_DIM, 32, 0, st>>>(L->sh_down.d_sc, L->sh_down.d_pk, e->d_xq8, e->d_xsc, e->d_sh_out, QW4_DIM, QW4_MOE_FF, 1.0f);
    // Routed experts down
    qw4_k_quantize_q8<<<(QW4_TOPK * QW4_MOE_FF / 32 + 3) / 4, 128, 0, st>>>(e->d_ff_act, e->d_xq8, e->d_xsc, QW4_TOPK * QW4_MOE_FF);
    qw4_k_moe_down_out<<<QW4_DIM, 32, 0, st>>>(e->d_slots, slot_row, e->d_top_idx, e->d_top_w, e->d_xq8, e->d_xsc, e->d_block_out);
    qw4_k_shared_gate_add<<<1, 256, 0, st>>>(e->d_mixed, L->sh_router, e->d_sh_out, e->d_block_out);
    qw4_run_hc_combine(e, &L->mlp_hc, st);
}

__global__ void qw4_k_apply_rep_penalty(float* __restrict__ logits, const int* __restrict__ recent, int n, float penalty) {
    int i = threadIdx.x;
    if (i >= n) return;
    int tid = recent[i];
    if (tid >= 0 && tid < QW4_VOCAB) {
        float v = logits[tid];
        logits[tid] = (v > 0.0f) ? (v / penalty) : (v * penalty);
    }
}

static void qw4_emit_graph_token(Qw4Engine* e, cudaStream_t st, int has_ple) {
    cudaMemsetAsync(e->d_miss_flag, 0, sizeof(int), st);
    int full_idx = 0;
    for (int l = 0; l < QW4_LAYERS; ++l) {
        if (l == 1 && has_ple) qw4_run_ple(e, st);
        qw4_run_layer_attn(e, l, full_idx, st);
        if (e->layers[l].is_full_attn) ++full_idx;
        qw4_run_layer_mlp_route(e, l, st);
        qw4_run_layer_mlp_finish(e, l, st);
    }
    qw4_run_hc_mix(e, &e->final_hc, st);
    qw4_k_quantize_q8<<<(QW4_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_mixed, e->d_xq8, e->d_xsc, QW4_DIM);
    qw4_k_matvec_q4_dp4a<<<QW4_VOCAB, 32, 0, st>>>(e->lm_head.d_sc, e->lm_head.d_pk, e->d_xq8, e->d_xsc, e->d_logits, QW4_VOCAB, QW4_DIM, 1.0f);
    qw4_k_apply_rep_penalty<<<1, 32, 0, st>>>(e->d_logits, e->d_recent_ids, 32, 1.12f);
    qw4_k_argmax<<<1, 256, 0, st>>>(e->d_logits, e->d_argmax, QW4_VOCAB);
}

EXPORT int qw4_forward_token_cpp(void* handle, const float* host_embed_f32, const float* host_ple_f32, int pos, int compute_logits) {
    Qw4Engine* e = (Qw4Engine*)handle;
    cudaStream_t st = e->stream;
    if (pos == 0) {
        e->recent_cnt = 0;
        for (int i = 0; i < 32; ++i) e->recent_hist[i] = -1;
    }
    cudaMemcpyAsync(e->d_mixed, host_embed_f32, QW4_DIM * sizeof(float), cudaMemcpyHostToDevice, st);
    qw4_k_init_res_hc<<<QW4_HCDIM / 256, 256, 0, st>>>(e->d_mixed, e->d_res_hc);
    if (host_ple_f32) {
        cudaMemcpyAsync(e->d_ple_emb, host_ple_f32, QW4_DIM * sizeof(float), cudaMemcpyHostToDevice, st);
    }
    cudaMemcpyAsync(e->d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_recent_ids, e->recent_hist, 32 * sizeof(int), cudaMemcpyHostToDevice, st);
    cudaMemsetAsync(e->d_miss_flag, 0, sizeof(int), st);

    if (compute_logits && e->task_bonus_host >= 0.10f) {
        if (!e->graph_greedy_exec) {
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                qw4_emit_graph_token(e, st, host_ple_f32 ? 1 : 0);
                if (cudaStreamEndCapture(st, &g) == cudaSuccess && g) {
                    cudaGraphInstantiate(&e->graph_greedy_exec, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                }
            }
        }
        if (e->graph_greedy_exec) {
            cudaGraphLaunch(e->graph_greedy_exec, st);
            int next_id = 0;
            cudaMemcpyAsync(&next_id, e->d_argmax, sizeof(int), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            e->recent_hist[e->recent_cnt % 32] = next_id;
            e->recent_cnt++;
            return next_id;
        }
    }

    int full_idx = 0;
    int top_ids[QW4_TOPK];
    for (int l = 0; l < QW4_LAYERS; ++l) {
        if (l == 1 && host_ple_f32) qw4_run_ple(e, st);
        qw4_run_layer_attn(e, l, full_idx, st);
        if (e->layers[l].is_full_attn) ++full_idx;
        qw4_run_layer_mlp_route(e, l, st);

        // Ensure Top-8 experts for layer l are in VRAM (upload from RAM or fetch via callback)
        cudaMemcpyAsync(top_ids, e->d_top_idx, QW4_TOPK * sizeof(int), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        for (int k = 0; k < QW4_TOPK; ++k) {
            int ex = top_ids[k];
            if (e->slot_map[l][ex] < 0) {
                if (!e->ram_w1_s[l][ex] && e->missing_cb) {
                    e->missing_cb(l, ex);
                }
                if (e->ram_w1_s[l][ex]) {
                    qw4_upload_expert_q4(handle, l, ex, e->ram_w1_s[l][ex], e->ram_w1_p[l][ex], e->ram_w2_s[l][ex], e->ram_w2_p[l][ex]);
                }
            }
        }
        qw4_run_layer_mlp_finish(e, l, st);
    }

    if (compute_logits) {
        qw4_run_hc_mix(e, &e->final_hc, st);
        qw4_k_quantize_q8<<<(QW4_DIM / 32 + 3) / 4, 128, 0, st>>>(e->d_mixed, e->d_xq8, e->d_xsc, QW4_DIM);
        qw4_k_matvec_q4_dp4a<<<QW4_VOCAB, 32, 0, st>>>(e->lm_head.d_sc, e->lm_head.d_pk, e->d_xq8, e->d_xsc, e->d_logits, QW4_VOCAB, QW4_DIM, 1.0f);
        qw4_k_argmax<<<1, 256, 0, st>>>(e->d_logits, e->d_argmax, QW4_VOCAB);
        int next_id = 0;
        cudaMemcpyAsync(&next_id, e->d_argmax, sizeof(int), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        e->recent_hist[e->recent_cnt % 32] = next_id;
        e->recent_cnt++;
        return next_id;
    }
    cudaStreamSynchronize(st);
    return 0;
}

EXPORT int qw4_forward_token_logits_cpp(
    void* handle, const float* host_embed_f32, const float* host_ple_f32, int pos, float* host_logits_out
) {
    Qw4Engine* e = (Qw4Engine*)handle;
    int next_id = qw4_forward_token_cpp(handle, host_embed_f32, host_ple_f32, pos, 1);
    if (host_logits_out) {
        cudaMemcpyAsync(host_logits_out, e->d_logits, (size_t)QW4_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
    }
    return next_id;
}

EXPORT void qw4_destroy(void* handle) {
    Qw4Engine* e = (Qw4Engine*)handle;
    if (!e) return;
    if (e->graph_greedy_exec) cudaGraphExecDestroy(e->graph_greedy_exec);
    cudaStreamDestroy(e->stream);
    for (int l = 0; l < QW4_LAYERS; ++l) {
        for (int x = 0; x < QW4_EXPERTS; ++x) {
            if (e->ram_w1_s[l][x]) free(e->ram_w1_s[l][x]);
            if (e->ram_w1_p[l][x]) free(e->ram_w1_p[l][x]);
            if (e->ram_w2_s[l][x]) free(e->ram_w2_s[l][x]);
            if (e->ram_w2_p[l][x]) free(e->ram_w2_p[l][x]);
        }
    }
    if (e->slots) {
        for (int i = 0; i < e->max_slots; ++i) {
            if (e->slots[i].w1_s) cudaFree(e->slots[i].w1_s);
            if (e->slots[i].w1_p) cudaFree(e->slots[i].w1_p);
            if (e->slots[i].w2_s) cudaFree(e->slots[i].w2_s);
            if (e->slots[i].w2_p) cudaFree(e->slots[i].w2_p);
        }
        free(e->slots);
    }
    free(e);
}
