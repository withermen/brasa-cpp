// Brasa-CPP v1.1.0 Native CUDA Kernels for .bcp (BRASA-VQ + Q4_G32 __dp4a + Activation-Space FWHT64)
// Supports Windows (x64), Linux/Ubuntu, Google Colab (T4 sm_75), and Kaggle (T4 sm_75).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

#include "brasa_moondream.cuh"
#include "brasa_qwen4.cuh"

// -----------------------------------------------------------------------------
// 1. Dequantize Q4_G32 -> float32
// -----------------------------------------------------------------------------
__global__ void k_dequant_q4_g32(
    const half* __restrict__ scales,
    const uint8_t* __restrict__ packed,
    float* __restrict__ out,
    int n_elements
) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int elem_base = pair_idx * 2;
    if (elem_base >= n_elements) return;

    int g = elem_base >> 5;
    float sc = __half2float(scales[g]);
    uint8_t byte_val = packed[pair_idx];
    out[elem_base] = (float)((int)(byte_val & 0x0F) - 8) * sc;
    if (elem_base + 1 < n_elements) {
        out[elem_base + 1] = (float)((int)((byte_val >> 4) & 0x0F) - 8) * sc;
    }
}

// -----------------------------------------------------------------------------
// 2. Quantize activation vector x[n] -> Q8_1 (int8_t[n] + float scales[n/32])
//    1 warp per 32-element group
// -----------------------------------------------------------------------------
__global__ void k_quantize_x_q8(
    const float* __restrict__ x,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_sc,
    int n
) {
    int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int idx = (g << 5) + lane;
    if (idx >= n) return;

    float v = x[idx];
    float mx = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    }
    float sc = (mx > 1e-8f) ? (mx / 127.0f) : 0.0f;
    float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
    if (lane == 0) x_sc[g] = sc;
    x_q8[idx] = (int8_t)__float2int_rn(v * inv);
}

// -----------------------------------------------------------------------------
// 3. Fast __dp4a Q4_G32 Matrix-Vector Multiply: y[out_f] = W_q4[out_f, in_f] @ x_q8[in_f]
//    4-way packed INT8xINT4 dot product per instruction!
// -----------------------------------------------------------------------------
__global__ void k_matvec_q4_g32_dp4a(
    const half* __restrict__ scales,
    const uint8_t* __restrict__ packed,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_sc,
    float* __restrict__ y,
    int out_f,
    int in_f
) {
    int row = blockIdx.x;
    if (row >= out_f) return;
    int lane = threadIdx.x & 31;
    int n_groups = in_f >> 5;
    int row_g_base = row * n_groups;
    int row_p_base = (row * in_f) >> 1;

    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        float w_sc = __half2float(scales[row_g_base + g]);
        float a_sc = x_sc[g];
        int p_off = row_p_base + (g << 4);
        int x_off = g << 5;

        int32_t dot_sum = 0;
        int32_t x_sum = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            // Load 2 bytes of packed 4-bit weights (4 weights) and 4 int8 activations
            uint8_t b0 = packed[p_off + 2 * i];
            uint8_t b1 = packed[p_off + 2 * i + 1];
            int32_t w_pack =
                ((int32_t)(b0 & 0x0F)) |
                (((int32_t)((b0 >> 4) & 0x0F)) << 8) |
                (((int32_t)(b1 & 0x0F)) << 16) |
                (((int32_t)((b1 >> 4) & 0x0F)) << 24);
            int32_t x_pack = *reinterpret_cast<const int32_t*>(x_q8 + x_off + 4 * i);
            dot_sum = __dp4a(w_pack, x_pack, dot_sum);
            x_sum = __dp4a(0x01010101, x_pack, x_sum);
        }
        // Subtract zero-point (8) from unsigned 4-bit nibbles
        acc += (float)(dot_sum - 8 * x_sum) * (w_sc * a_sc);
    }

    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, off);
    }
    if (lane == 0) y[row] = acc;
}

// -----------------------------------------------------------------------------
// 4. Legacy FP32-exact Q4_G32 matvec (kept for 100% backward compat)
// -----------------------------------------------------------------------------
__global__ void k_matvec_q4_g32(
    const half* __restrict__ scales,
    const uint8_t* __restrict__ packed,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_f,
    int in_f
) {
    int row = blockIdx.x;
    if (row >= out_f) return;
    int lane = threadIdx.x & 31;
    int n_groups = in_f >> 5;
    int row_g_base = row * n_groups;
    int row_p_base = (row * in_f) >> 1;

    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        float sc = __half2float(scales[row_g_base + g]);
        int p_off = row_p_base + (g << 4);
        int x_off = g << 5;
        float g_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint8_t b = packed[p_off + i];
            float w0 = (float)((int)(b & 0x0F) - 8);
            float w1 = (float)((int)((b >> 4) & 0x0F) - 8);
            g_sum += w0 * x[x_off + 2 * i] + w1 * x[x_off + 2 * i + 1];
        }
        acc += g_sum * sc;
    }

    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, off);
    }
    if (lane == 0) y[row] = acc;
}

// -----------------------------------------------------------------------------
// 5. Direct VQ4D Matrix-Vector Multiply: y[out_f] = W_vq[out_f, in_f] @ x[in_f]
// -----------------------------------------------------------------------------
__global__ void k_matvec_vq4d(
    const half* __restrict__ codebook,
    const half* __restrict__ scales,
    const uint8_t* __restrict__ indices,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_f,
    int in_f
) {
    __shared__ float s_cb[256 * 4];
    for (int i = threadIdx.x; i < 256 * 4; i += blockDim.x) {
        s_cb[i] = __half2float(codebook[i]);
    }
    __syncthreads();

    int row = blockIdx.x;
    if (row >= out_f) return;
    int lane = threadIdx.x & 31;
    int n_groups = in_f >> 6;
    int row_g_base = row * n_groups;
    int row_q_base = (row * in_f) >> 2;

    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        float sc = __half2float(scales[row_g_base + g]);
        int q_off = row_q_base + (g << 4);
        int x_off = g << 6;
        float g_sum = 0.0f;
        #pragma unroll
        for (int q = 0; q < 16; ++q) {
            int cb = (int)indices[q_off + q] * 4;
            int xi = x_off + (q << 2);
            g_sum += s_cb[cb + 0] * x[xi + 0]
                   + s_cb[cb + 1] * x[xi + 1]
                   + s_cb[cb + 2] * x[xi + 2]
                   + s_cb[cb + 3] * x[xi + 3];
        }
        acc += g_sum * sc;
    }

    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, off);
    }
    if (lane == 0) y[row] = acc;
}

// -----------------------------------------------------------------------------
// 6. Fast Block-64 Walsh-Hadamard Transform on 1D vector (O(N) activation space!)
//    1 block of 64 threads per 64-element block
// -----------------------------------------------------------------------------
__global__ void k_fwht64_vec(const float* __restrict__ in, float* __restrict__ out, int n) {
    __shared__ float s[64];
    int base = blockIdx.x * 64;
    int tid = threadIdx.x;
    if (base + tid >= n) return;
    s[tid] = in[base + tid];
    __syncthreads();

    for (int stride = 1; stride < 64; stride <<= 1) {
        int pair = tid ^ stride;
        float a = s[tid];
        float b = s[pair];
        __syncthreads();
        s[tid] = (tid < pair) ? (a + b) : (b - a);
        __syncthreads();
    }
    out[base + tid] = s[tid] * 0.125f; // 1 / sqrt(64)
}

// -----------------------------------------------------------------------------
// Persistent Resident GPU Handle (Eliminates cudaMalloc/cudaFree overhead!)
// -----------------------------------------------------------------------------
struct BrasaCtx {
    float* d_x;
    float* d_y;
    int8_t* d_xq8;
    float* d_xsc;
    int max_dim;
};

EXPORT void* brasa_ctx_create(int max_dim) {
    BrasaCtx* ctx = (BrasaCtx*)calloc(1, sizeof(BrasaCtx));
    if (!ctx) return nullptr;
    ctx->max_dim = max_dim;
    if (cudaMalloc(&ctx->d_x, (size_t)max_dim * sizeof(float)) != cudaSuccess) { free(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_y, (size_t)max_dim * sizeof(float)) != cudaSuccess) { cudaFree(ctx->d_x); free(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_xq8, (size_t)max_dim * sizeof(int8_t)) != cudaSuccess) { cudaFree(ctx->d_x); cudaFree(ctx->d_y); free(ctx); return nullptr; }
    if (cudaMalloc(&ctx->d_xsc, (size_t)(max_dim / 32 + 1) * sizeof(float)) != cudaSuccess) {
        cudaFree(ctx->d_x); cudaFree(ctx->d_y); cudaFree(ctx->d_xq8); free(ctx); return nullptr;
    }
    return ctx;
}

EXPORT void brasa_ctx_destroy(void* handle) {
    BrasaCtx* ctx = (BrasaCtx*)handle;
    if (!ctx) return;
    if (ctx->d_x) cudaFree(ctx->d_x);
    if (ctx->d_y) cudaFree(ctx->d_y);
    if (ctx->d_xq8) cudaFree(ctx->d_xq8);
    if (ctx->d_xsc) cudaFree(ctx->d_xsc);
    free(ctx);
}

EXPORT void* brasa_gpu_alloc_copy(const void* host_ptr, size_t nbytes) {
    void* d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, nbytes) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d_ptr, host_ptr, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_ptr);
        return nullptr;
    }
    return d_ptr;
}

EXPORT void brasa_gpu_free(void* d_ptr) {
    if (d_ptr) cudaFree(d_ptr);
}

EXPORT int brasa_ctx_matvec_q4_dp4a(
    void* handle,
    const void* d_scales,
    const void* d_packed,
    const float* x_host,
    float* y_host,
    int out_f,
    int in_f
) {
    BrasaCtx* ctx = (BrasaCtx*)handle;
    if (!ctx || in_f > ctx->max_dim || out_f > ctx->max_dim) return -1;

    cudaMemcpy(ctx->d_x, x_host, (size_t)in_f * sizeof(float), cudaMemcpyHostToDevice);
    int n_groups = in_f >> 5;
    int warps_per_blk = 4;
    int q_blocks = (n_groups + warps_per_blk - 1) / warps_per_blk;
    k_quantize_x_q8<<<q_blocks, warps_per_blk * 32>>>(ctx->d_x, ctx->d_xq8, ctx->d_xsc, in_f);
    k_matvec_q4_g32_dp4a<<<out_f, 32>>>((const half*)d_scales, (const uint8_t*)d_packed, ctx->d_xq8, ctx->d_xsc, ctx->d_y, out_f, in_f);
    cudaMemcpy(y_host, ctx->d_y, (size_t)out_f * sizeof(float), cudaMemcpyDeviceToHost);
    return 0;
}

// -----------------------------------------------------------------------------
// Standard C ABI Exports
// -----------------------------------------------------------------------------
EXPORT int brasa_cuda_device_info(int* major, int* minor, double* free_mb, double* total_mb) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return -1;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1;
    if (major) *major = prop.major;
    if (minor) *minor = prop.minor;
    if (free_mb) *free_mb = (double)free_b / 1048576.0;
    if (total_mb) *total_mb = (double)total_b / 1048576.0;
    return 0;
}

EXPORT int brasa_dequant_q4_g32_host(
    const void* scales_host,
    const void* packed_host,
    float* out_host,
    int n_elements
) {
    int n_groups = n_elements / 32;
    size_t sc_bytes = (size_t)n_groups * sizeof(half);
    size_t pk_bytes = (size_t)(n_elements / 2);
    size_t out_bytes = (size_t)n_elements * sizeof(float);

    half* d_sc = nullptr;
    uint8_t* d_pk = nullptr;
    float* d_out = nullptr;
    if (cudaMalloc(&d_sc, sc_bytes) != cudaSuccess) return -1;
    if (cudaMalloc(&d_pk, pk_bytes) != cudaSuccess) { cudaFree(d_sc); return -2; }
    if (cudaMalloc(&d_out, out_bytes) != cudaSuccess) { cudaFree(d_sc); cudaFree(d_pk); return -3; }

    cudaMemcpy(d_sc, scales_host, sc_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pk, packed_host, pk_bytes, cudaMemcpyHostToDevice);

    int pairs = (n_elements + 1) / 2;
    int threads = 256;
    int blocks = (pairs + threads - 1) / threads;
    k_dequant_q4_g32<<<blocks, threads>>>(d_sc, d_pk, d_out, n_elements);
    cudaMemcpy(out_host, d_out, out_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_sc);
    cudaFree(d_pk);
    cudaFree(d_out);
    return 0;
}

EXPORT int brasa_matvec_q4_g32_host(
    const void* scales_host,
    const void* packed_host,
    const float* x_host,
    float* y_host,
    int out_f,
    int in_f
) {
    int n_elements = out_f * in_f;
    size_t sc_bytes = (size_t)(n_elements / 32) * sizeof(half);
    size_t pk_bytes = (size_t)(n_elements / 2);
    size_t x_bytes = (size_t)in_f * sizeof(float);
    size_t y_bytes = (size_t)out_f * sizeof(float);

    half* d_sc = nullptr;
    uint8_t* d_pk = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    if (cudaMalloc(&d_sc, sc_bytes) != cudaSuccess) return -1;
    if (cudaMalloc(&d_pk, pk_bytes) != cudaSuccess) { cudaFree(d_sc); return -2; }
    if (cudaMalloc(&d_x, x_bytes) != cudaSuccess) { cudaFree(d_sc); cudaFree(d_pk); return -3; }
    if (cudaMalloc(&d_y, y_bytes) != cudaSuccess) { cudaFree(d_sc); cudaFree(d_pk); cudaFree(d_x); return -4; }

    cudaMemcpy(d_sc, scales_host, sc_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pk, packed_host, pk_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x_host, x_bytes, cudaMemcpyHostToDevice);

    k_matvec_q4_g32<<<out_f, 32>>>(d_sc, d_pk, d_x, d_y, out_f, in_f);
    cudaMemcpy(y_host, d_y, y_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_sc);
    cudaFree(d_pk);
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}

EXPORT int brasa_matvec_vq4d_host(
    const void* codebook_host,
    const void* scales_host,
    const void* indices_host,
    const float* x_host,
    float* y_host,
    int out_f,
    int in_f
) {
    int n_elements = out_f * in_f;
    size_t cb_bytes = 256 * 4 * sizeof(half);
    size_t sc_bytes = (size_t)(n_elements / 64) * sizeof(half);
    size_t idx_bytes = (size_t)(n_elements / 4);
    size_t x_bytes = (size_t)in_f * sizeof(float);
    size_t y_bytes = (size_t)out_f * sizeof(float);

    half *d_cb = nullptr, *d_sc = nullptr;
    uint8_t* d_idx = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    if (cudaMalloc(&d_cb, cb_bytes) != cudaSuccess) return -1;
    if (cudaMalloc(&d_sc, sc_bytes) != cudaSuccess) { cudaFree(d_cb); return -2; }
    if (cudaMalloc(&d_idx, idx_bytes) != cudaSuccess) { cudaFree(d_cb); cudaFree(d_sc); return -3; }
    if (cudaMalloc(&d_x, x_bytes) != cudaSuccess) { cudaFree(d_cb); cudaFree(d_sc); cudaFree(d_idx); return -4; }
    if (cudaMalloc(&d_y, y_bytes) != cudaSuccess) { cudaFree(d_cb); cudaFree(d_sc); cudaFree(d_idx); cudaFree(d_x); return -5; }

    cudaMemcpy(d_cb, codebook_host, cb_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc, scales_host, sc_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_idx, indices_host, idx_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x_host, x_bytes, cudaMemcpyHostToDevice);

    k_matvec_vq4d<<<out_f, 32>>>(d_cb, d_sc, d_idx, d_x, d_y, out_f, in_f);
    cudaMemcpy(y_host, d_y, y_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_cb);
    cudaFree(d_sc);
    cudaFree(d_idx);
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}
