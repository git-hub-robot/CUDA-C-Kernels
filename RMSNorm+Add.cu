// First, the split kernels; RMSNorm and Add separately.
// RMSNorm:
__global__
void norm(float* tensor, float* out, int num_cols){
    // Grid Launch dims: (rows, )
    // Block Launch dims: (1024, 1, 1) <-- 32 warps
    
    // Reduction within warp uses __shfl_xor_sync butterfly reduce
    // Reduction across warps in block uses SMEM

    int row = blockIdx.x;
    
    // Compute partial RMS squares
    float acc = 0;
    for(int index = threadIdx.x; index < num_cols; index += blockDim.x){
        float v = tensor[index + row * num_cols];
        acc += v * v;
    }

    // Reduce RMS within warp first with butterfly shuffle
    for(int offset = 16; offset > 0; offset >>= 1){
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }

    // Reduce RMS across warps, within block
    // Can do this using SMEM.
    // Step 1: Write to SMEM.
    __shared__ float reduce[32]; // 32 warps
    if(threadIdx.x % 32 == 0){
        int warpIdx = threadIdx.x / 32;
        reduce[warpIdx] = acc;
    }
    __syncthreads(); // sync all threads in our threadblock
    // sync threads is required because some warps might finish early

    // Step 2: add up each with butterfly add.
    // If the num_warps = 16 or less, you would just take % num_warps
    // and start the butterfly shfl at num_warps / 2
    acc = reduce[threadIdx.x % 32];
    // No need for SMEM (float array reduce) anymore
    cudaTriggerProgrammaticLaunchCompletion();

    for(int offset = 16; offset > 0; offset >>= 1){
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }

    acc /= num_cols;
    float rstd = rsqrtf(acc+0.00001f);

    // Multiply everything by rstd
    for(int index = threadIdx.x; index < num_cols; index += blockDim.x){
        float val = tensor[index + row * num_cols];
        val *= rstd;
        out[index + row * num_cols] = val;
    }
}

__global__
void add(float* x, float* y, float* out, int num_rows, int num_cols){
    // Grid dims: (num_rows, )
    // Block dims: (num_warps * 32, )
    int row = blockIdx.x;
    cudaGridDependencySynchronize();

    for(int i = threadIdx.x; i < num_cols; i += blockDim.x){
        float xval = x[i + row*num_cols];
        float yval = y[i + row*num_cols];
        out[i + row*num_cols] = xval + yval;
    }
}

__global__
void fused(float* tensor, float* add, float* out, int num_rows, int num_cols){
    // fuse norm + add

    int row = blockIdx.x;
    
    float acc = 0;
    for(int index = threadIdx.x; index < num_cols; index += blockDim.x){
        float v = tensor[index + row * num_cols];
        acc += v * v;
    }

    for(int offset = 16; offset > 0; offset >>= 1){
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }

    __shared__ float reduce[32]; // 32 warps
    if(threadIdx.x % 32 == 0){
        int warpIdx = threadIdx.x / 32;
        reduce[warpIdx] = acc;
    }
    __syncthreads();

    acc = reduce[threadIdx.x % 32];
    for(int offset = 16; offset > 0; offset >>= 1){
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }

    acc /= num_cols;
    float rstd = rsqrtf(acc + 0.00001f);

    for(int index = threadIdx.x; index < num_cols; index += blockDim.x){
        float val = tensor[index + row * num_cols] * rstd;
        float add2val = add[index + row * num_cols];
        out[index + row * num_cols] = val + add2val;
    }
}

// AI Generated to test it
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                     \
                __FILE__, __LINE__, cudaGetErrorString(err));            \
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
} while (0)

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float max_err = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        max_err = fmaxf(max_err, fabsf(a[i] - b[i]));
    }
    return max_err;
}

template <typename Fn>
float benchmark_ms(Fn&& launch_fn, cudaStream_t stream, int warmup = 20, int iters = 200) {
    for (int i = 0; i < warmup; ++i) launch_fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iters; ++i) launch_fn();
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return total_ms / iters;
}

int main() {
    const int num_rows = 4096;   // tested 64, 256, 4096
    const int num_cols = 4096;
    const size_t n = static_cast<size_t>(num_rows) * num_cols;
    const size_t bytes = n * sizeof(float);

    std::vector<float> h_x(n), h_y(n);
    for (size_t i = 0; i < n; ++i) {
        h_x[i] = static_cast<float>((i % 100) - 50) * 0.02f;
        h_y[i] = static_cast<float>((i % 73) - 36) * 0.03f;
    }

    float *d_x, *d_y, *d_mid, *d_out_split, *d_out_pdl, *d_out_fused;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_mid, bytes));
    CUDA_CHECK(cudaMalloc(&d_out_split, bytes));
    CUDA_CHECK(cudaMalloc(&d_out_pdl, bytes));
    CUDA_CHECK(cudaMalloc(&d_out_fused, bytes));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), bytes, cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Configure PDL launch attributes for the secondary kernel (add)
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t pdl_cfg = {0};
    pdl_cfg.gridDim = dim3(num_rows);
    pdl_cfg.blockDim = dim3(1024);
    pdl_cfg.dynamicSmemBytes = 0;
    pdl_cfg.stream = stream;
    pdl_cfg.attrs = attrs;
    pdl_cfg.numAttrs = 1;

    auto run_split = [&]() {
        norm<<<num_rows, 1024, 0, stream>>>(d_x, d_mid, num_cols);
        add<<<num_rows, 1024, 0, stream>>>(d_mid, d_y, d_out_split, num_rows, num_cols);
    };

    auto run_pdl = [&]() {
        norm<<<num_rows, 1024, 0, stream>>>(d_x, d_mid, num_cols);
        CUDA_CHECK(cudaLaunchKernelEx(&pdl_cfg, add, d_mid, d_y, d_out_pdl, num_rows, num_cols));
    };

    auto run_fused = [&]() {
        fused<<<num_rows, 1024, 0, stream>>>(d_x, d_y, d_out_fused, num_rows, num_cols);
    };

    // 1. Correctness check
    run_split();
    run_pdl();
    run_fused();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_split(n), h_pdl(n), h_fused(n);
    CUDA_CHECK(cudaMemcpy(h_split.data(), d_out_split, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_pdl.data(),   d_out_pdl,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fused.data(), d_out_fused, bytes, cudaMemcpyDeviceToHost));

    printf("Max diff (split vs fused): %e\n", max_abs_diff(h_split, h_fused));
    printf("Max diff (PDL   vs fused): %e\n", max_abs_diff(h_pdl, h_fused));

    // 2. Latency benchmark
    float t_split = benchmark_ms(run_split, stream);
    float t_pdl   = benchmark_ms(run_pdl,   stream);
    float t_fused = benchmark_ms(run_fused, stream);

    printf("Split (no PDL): %.4f ms\n", t_split);
    printf("Split (PDL)   : %.4f ms\n", t_pdl);
    printf("Fused         : %.4f ms\n", t_fused);

    CUDA_CHECK(cudaStreamDestroy(stream));
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_mid);
    cudaFree(d_out_split); cudaFree(d_out_pdl); cudaFree(d_out_fused);
    return 0;
}