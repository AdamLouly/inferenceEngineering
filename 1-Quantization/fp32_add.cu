#include "quant_common.cuh"

__global__ void fp32_add_kernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ out,
                                int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

static void print_samples(const std::vector<float>& a,
                          const std::vector<float>& b,
                          const std::vector<float>& out_fp32) {
    std::vector<int> idxs = {0, 1, 2, 123, 999, static_cast<int>(a.size()) - 1};
    for (int i : idxs) {
        std::cout << "i=" << i
                  << " a=" << a[i]
                  << " b=" << b[i]
                  << " fp32=" << out_fp32[i]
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
    Tensor1D<float> out_fp32(n);

    fill_inputs(a, b);

    a.h2d();
    b.h2d();

    fp32_add_kernel<<<blocks, threads>>>(a.d_ptr, b.d_ptr, out_fp32.d_ptr, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    out_fp32.d2h();

    std::vector<float> host_a(a.h_ptr, a.h_ptr + n);
    std::vector<float> host_b(b.h_ptr, b.h_ptr + n);
    std::vector<float> host_fp32(out_fp32.h_ptr, out_fp32.h_ptr + n);

    print_samples(host_a, host_b, host_fp32);

    float fp32_ms = time_fp32_add_ms(a, b, out_fp32, n, blocks, threads, iters, fp32_add_kernel);
    std::cout << "FP32 add avg ms: " << fp32_ms << "\n";
    std::cout << "OK\n";
    return 0;
}
