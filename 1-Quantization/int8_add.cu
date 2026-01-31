#include "quant_common.cuh"

__device__ __forceinline__ int clamp_int8(int x) {
    return max(-128, min(127, x));
}

__global__ void quantize_int8_kernel(const float* __restrict__ src,
                                     int8_t* __restrict__ dst,
                                     int n,
                                     float scale,
                                     int zero_point) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float q = src[idx] / scale + static_cast<float>(zero_point);
        int qi = clamp_int8(__float2int_rn(q));
        dst[idx] = static_cast<int8_t>(qi);
    }
}

__global__ void int8_add_kernel(const int8_t* __restrict__ a,
                                const int8_t* __restrict__ b,
                                int32_t* __restrict__ out,
                                int n,
                                int zero_point) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int ai = static_cast<int>(a[idx]);
        int bi = static_cast<int>(b[idx]);
        out[idx] = (ai - zero_point) + (bi - zero_point);
    }
}

__global__ void dequantize_int32_kernel(const int32_t* __restrict__ src,
                                        float* __restrict__ dst,
                                        int n,
                                        float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = static_cast<float>(src[idx]) * scale;
    }
}

static void print_samples(const std::vector<float>& a,
                          const std::vector<float>& b,
                          const std::vector<float>& out_int8,
                          const QuantParams& qp) {
    std::vector<int> idxs = {0, 1, 2, 123, 999, static_cast<int>(a.size()) - 1};
    for (int i : idxs) {
        std::cout << "i=" << i
                  << " a=" << a[i]
                  << " b=" << b[i]
                  << " int8=" << out_int8[i]
                  << " scale=" << qp.scale
                  << " zp=" << qp.zero_point
                  << "\n";
    }
}

int main() {
    const int n = 1 << 28;
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    const int iters = 200;

    Tensor1D<float> a(n);
    Tensor1D<float> b(n);
    Tensor1D<float> out_int8(n);
    Tensor1D<int8_t> a_q(n);
    Tensor1D<int8_t> b_q(n);
    Tensor1D<int32_t> sum_q(n);

    fill_inputs(a, b);

    std::vector<float> host_a(a.h_ptr, a.h_ptr + n);
    std::vector<float> host_b(b.h_ptr, b.h_ptr + n);
    QuantParams qp = calibrate_int8_params(host_a, host_b);

    std::cout << "Calibration => scale=" << qp.scale
              << " zero_point=" << qp.zero_point << "\n";

    a.h2d();
    b.h2d();

    quantize_int8_kernel<<<blocks, threads>>>(a.d_ptr, a_q.d_ptr, n, qp.scale, qp.zero_point);
    quantize_int8_kernel<<<blocks, threads>>>(b.d_ptr, b_q.d_ptr, n, qp.scale, qp.zero_point);
    int8_add_kernel<<<blocks, threads>>>(a_q.d_ptr, b_q.d_ptr, sum_q.d_ptr, n, qp.zero_point);
    dequantize_int32_kernel<<<blocks, threads>>>(sum_q.d_ptr, out_int8.d_ptr, n, qp.scale);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    out_int8.d2h();

    std::vector<float> host_int8(out_int8.h_ptr, out_int8.h_ptr + n);

    print_samples(host_a, host_b, host_int8, qp);

    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        int8_add_kernel<<<blocks, threads>>>(a_q.d_ptr, b_q.d_ptr, sum_q.d_ptr, n, qp.zero_point);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::cout << "INT8 add only avg ms: " << (ms / static_cast<float>(iters)) << "\n";
    std::cout << "OK\n";
    return 0;
}
