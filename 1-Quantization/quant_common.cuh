#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#define CUDA_CHECK(expr) do { \
    cudaError_t err_ = (expr); \
    if (err_ != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err_) \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        std::exit(1); \
    } \
} while (0)

template <typename T>
struct Tensor1D {
    int n = 0;
    T* d_ptr = nullptr;
    T* h_ptr = nullptr;

    explicit Tensor1D(int n_) : n(n_) {
        CUDA_CHECK(cudaMalloc(&d_ptr, n * sizeof(T)));
        h_ptr = new T[n];
    }

    ~Tensor1D() {
        if (d_ptr) {
            CUDA_CHECK(cudaFree(d_ptr));
        }
        if (h_ptr) {
            delete[] h_ptr;
        }
    }

    void h2d() {
        CUDA_CHECK(cudaMemcpy(d_ptr, h_ptr, n * sizeof(T), cudaMemcpyHostToDevice));
    }

    void d2h() {
        CUDA_CHECK(cudaMemcpy(h_ptr, d_ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

struct QuantParams {
    float scale = 1.0f;
    int zero_point = 0;
};

inline QuantParams calibrate_int8_params(const std::vector<float>& a,
                                         const std::vector<float>& b) {
    auto [min_a, max_a] = std::minmax_element(a.begin(), a.end());
    auto [min_b, max_b] = std::minmax_element(b.begin(), b.end());
    float min_v = std::min(*min_a, *min_b);
    float max_v = std::max(*max_a, *max_b);

    if (max_v == min_v) {
        return QuantParams{1.0f, 0};
    }

    float scale = (max_v - min_v) / 255.0f;
    if (scale < 1e-8f) {
        scale = 1e-8f;
    }
    int zero_point = static_cast<int>(std::lround(-min_v / scale)) - 128;
    zero_point = std::min(127, std::max(-128, zero_point));
    return QuantParams{scale, zero_point};
}

inline void report_error(const std::vector<float>& fp32_out,
                         const std::vector<float>& quant_out) {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    for (size_t i = 0; i < fp32_out.size(); ++i) {
        double diff = std::abs(fp32_out[i] - quant_out[i]);
        max_abs = std::max(max_abs, diff);
        mean_abs += diff;
    }
    mean_abs /= static_cast<double>(fp32_out.size());
    std::cout << "Max abs error: " << max_abs << "\n";
    std::cout << "Mean abs error: " << mean_abs << "\n";
}

inline void fill_inputs(Tensor1D<float>& a, Tensor1D<float>& b) {
    for (int i = 0; i < a.n; ++i) {
        float x = static_cast<float>(i) * 0.001f;
        a.h_ptr[i] = std::sin(x) * 3.1f + std::cos(0.1f * x) * 2.2f;
        b.h_ptr[i] = std::cos(x) * 1.7f - std::sin(0.05f * x) * 2.9f;
    }
}

inline float time_fp32_add_ms(const Tensor1D<float>& a,
                              const Tensor1D<float>& b,
                              Tensor1D<float>& out,
                              int n,
                              int blocks,
                              int threads,
                              int iters,
                              void (*kernel)(const float*, const float*, float*, int)) {
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        kernel<<<blocks, threads>>>(a.d_ptr, b.d_ptr, out.d_ptr, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / static_cast<float>(iters);
}

inline float time_int8_add_ms(const Tensor1D<float>& a,
                              const Tensor1D<float>& b,
                              Tensor1D<float>& out,
                              int n,
                              float scale,
                              int zero_point,
                              int blocks,
                              int threads,
                              int iters,
                              void (*kernel)(const float*, const float*, float*, int, float, int)) {
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        kernel<<<blocks, threads>>>(a.d_ptr, b.d_ptr, out.d_ptr, n, scale, zero_point);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / static_cast<float>(iters);
}
