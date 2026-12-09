// Tile dimensions (8 x 8) are constexprs
constexpr int TILE_M = 8;
constexpr int TILE_N = 8;
constexpr int BLOCK_M = 16;
constexpr int BLOCK_N = 16;
constexpr int BLOCK_K = 16;

// Use const for read-only
// Use __restrict__ on the ones that don't overlap (no alias), so the compiler
// can make it faster.
__global__
void matmul(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K){
    // Grid Launch: [ceil(N / (TILE_N * BLOCK_N), ceil(M / (TILE_M * BLOCK_M)))]
    // Block Launch: [BLOCK_N, BLOCK_M]
    // ^^ (x, y, z) cartesian order; not row-col order.

    // Initialize SMEM
    __shared__ float A_smem[TILE_M * BLOCK_M][BLOCK_K];
    __shared__ float B_smem[BLOCK_K][TILE_N * BLOCK_N];

    // Initialize accumulator
    float acc[TILE_M][TILE_N] = {0};

    // Calculate start in M, N dims:
    int start_M = blockIdx.y * blockDim.y * TILE_M;
    int start_N = blockIdx.x * blockDim.x * TILE_N;

    // Make loop that walks along K dimension with stride BLOCK_K
    for(int start_K = 0; start_K < K; start_K += BLOCK_K){
        // Inside loop:
        // Step 1: Stage to SMEM
        // A has a [TILE_M * BLOCK_M][BLOCK_K].
        // Write in a strided loop [mod BLOCK_M, mod BLOCK_N]
        for(int m = threadIdx.y; m < TILE_M * BLOCK_M; m += BLOCK_M){
            for(int k = threadIdx.x; k < BLOCK_K; k += BLOCK_N){
                int global_m = m + start_M;
                int global_k = k + start_K;
                if(global_m < M && global_k < K){
                    A_smem[m][k] = A[global_m * K + global_k];
                }else{
                    A_smem[m][k] = 0;
                }
            }
        }
        
        // B has [BLOCK_K][TILE_N * BLOCK_N].
        for(int k = threadIdx.y; k < BLOCK_K; k += BLOCK_M){
            for(int n = threadIdx.x; n < TILE_N * BLOCK_N; n += BLOCK_N){
                int global_k = k + start_K;
                int global_n = n + start_N;
                if(global_k < K && global_n < N){
                    B_smem[k][n] = B[global_k * N + global_n];
                }else{
                    B_smem[k][n] = 0;
                }
            }
        }

        __syncthreads();
        // sync before copying smem to registers to make sure smem is done loading

        // Step 2: Load the thread's [TILE_M, BLOCK_K] and [BLOCK_K, TILE_N] of A, B to registers, one slice at a time in a loop.
        // Note: The sizes have to be known at compile time or it'll automatically spill to local memory (in global space).
        // Note 2: The indices ALSO should be statically known at compile time or it may cause register spilling
        float A_reg[TILE_M];
        float B_reg[TILE_N];
        
        for(int k = 0; k < BLOCK_K; k++){
            // Load to A_reg:
            // [TILE_M, BLOCK_K] <-- take TILE_M rows of BLOCK_K, rows strided by BlockDim.x = BLOCK_M
            // Full row is copied each time.
            // Note that adjacent threadIdx.x are reading the same SMEM location, so it is broadcast (no bank conflict).
            // Load to A_reg:
            for(int m = 0; m < TILE_M; m++){
                A_reg[m] = A_smem[m * BLOCK_M + threadIdx.y][k];
            }

            // Load to B_reg:
            for(int n = 0; n < TILE_N; n++){
                B_reg[n] = B_smem[k][n * BLOCK_N + threadIdx.x];
            }
            // block/grid dim are treated as runtime values, so using
            // indices that depend on them in a register array will spill to local mem.
            // thread id and block id are also treated as runtime value, for the record.

            // No __syncthreads() needed because the threads are not cooperatively loading anything;
            // The registers are fully loaded by each thread individually and private to each thread.

            // Step 3: Accumulate the output in registers, inside of the loop
            for(int m = 0; m < TILE_M; m++){
                for(int n = 0; n < TILE_N; n++){
                    acc[m][n] += A_reg[m] * B_reg[n];
                }
            }
        }

        __syncthreads();
        // Wait to finish updating accumulator before next iteration
        // It's possible that slow thread may be still copying SMEM to registers
        // when fast thread finishes and starts overwriting SMEM
    }

    cudaTriggerProgrammaticLaunchCompletion();

    for(int m = 0; m < TILE_M; m++){
        for(int n = 0; n < TILE_N; n++){
            // Step 4: write output
            int C_row = TILE_M * BLOCK_M * blockIdx.y + m * BLOCK_M + threadIdx.y;
            int C_col = TILE_N * BLOCK_N * blockIdx.x + n * BLOCK_N + threadIdx.x;
            if(C_row < M && C_col < N) C[C_row * N + C_col] = acc[m][n];
        }
    }

}

__global__
void relu(float* A, int num_cols){
    // Grid: (num_rows, )
    // Block: (32*num_warps, )
    cudaGridDependencySynchronize();
    for(int i = threadIdx.x; i < num_cols; i += blockDim.x){
        float v = A[blockIdx.x * num_cols + i];
        if(v < 0){
            A[blockIdx.x * num_cols + i] = 0;
        }
    }
}

__global__
void fused(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K){
    // Grid Launch: [ceil(N / (TILE_N * BLOCK_N), ceil(M / (TILE_M * BLOCK_M)))]
    // Block Launch: [BLOCK_N, BLOCK_M]
    // ^^ (x, y, z) cartesian order; not row-col order.

    // Initialize SMEM
    __shared__ float A_smem[TILE_M * BLOCK_M][BLOCK_K];
    __shared__ float B_smem[BLOCK_K][TILE_N * BLOCK_N];

    // Initialize accumulator
    float acc[TILE_M][TILE_N] = {0};

    // Calculate start in M, N dims:
    int start_M = blockIdx.y * blockDim.y * TILE_M;
    int start_N = blockIdx.x * blockDim.x * TILE_N;

    // Make loop that walks along K dimension with stride BLOCK_K
    for(int start_K = 0; start_K < K; start_K += BLOCK_K){
        // Inside loop:
        // Step 1: Stage to SMEM
        // A has a [TILE_M * BLOCK_M][BLOCK_K].
        // Write in a strided loop [mod BLOCK_M, mod BLOCK_N]
        for(int m = threadIdx.y; m < TILE_M * BLOCK_M; m += BLOCK_M){
            for(int k = threadIdx.x; k < BLOCK_K; k += BLOCK_N){
                int global_m = m + start_M;
                int global_k = k + start_K;
                if(global_m < M && global_k < K){
                    A_smem[m][k] = A[global_m * K + global_k];
                }else{
                    A_smem[m][k] = 0;
                }
            }
        }
        
        // B has [BLOCK_K][TILE_N * BLOCK_N].
        for(int k = threadIdx.y; k < BLOCK_K; k += BLOCK_M){
            for(int n = threadIdx.x; n < TILE_N * BLOCK_N; n += BLOCK_N){
                int global_k = k + start_K;
                int global_n = n + start_N;
                if(global_k < K && global_n < N){
                    B_smem[k][n] = B[global_k * N + global_n];
                }else{
                    B_smem[k][n] = 0;
                }
            }
        }

        __syncthreads();
        // sync before copying smem to registers to make sure smem is done loading

        // Step 2: Load the thread's [TILE_M, BLOCK_K] and [BLOCK_K, TILE_N] of A, B to registers, one slice at a time in a loop.
        // Note: The sizes have to be known at compile time or it'll automatically spill to local memory (in global space).
        // Note 2: The indices ALSO should be statically known at compile time or it may cause register spilling
        float A_reg[TILE_M];
        float B_reg[TILE_N];
        
        for(int k = 0; k < BLOCK_K; k++){
            // Load to A_reg:
            // [TILE_M, BLOCK_K] <-- take TILE_M rows of BLOCK_K, rows strided by BlockDim.x = BLOCK_M
            // Full row is copied each time.
            // Note that adjacent threadIdx.x are reading the same SMEM location, so it is broadcast (no bank conflict).
            // Load to A_reg:
            for(int m = 0; m < TILE_M; m++){
                A_reg[m] = A_smem[m * BLOCK_M + threadIdx.y][k];
            }

            // Load to B_reg:
            for(int n = 0; n < TILE_N; n++){
                B_reg[n] = B_smem[k][n * BLOCK_N + threadIdx.x];
            }
            // block/grid dim are treated as runtime values, so using
            // indices that depend on them in a register array will spill to local mem.
            // thread id and block id are also treated as runtime value, for the record.

            // No __syncthreads() needed because the threads are not cooperatively loading anything;
            // The registers are fully loaded by each thread individually and private to each thread.

            // Step 3: Accumulate the output in registers, inside of the loop
            for(int m = 0; m < TILE_M; m++){
                for(int n = 0; n < TILE_N; n++){
                    acc[m][n] += A_reg[m] * B_reg[n];
                }
            }
        }

        __syncthreads();
        // Wait to finish updating accumulator before next iteration
        // It's possible that slow thread may be still copying SMEM to registers
        // when fast thread finishes and starts overwriting SMEM
    }

    for(int m = 0; m < TILE_M; m++){
        for(int n = 0; n < TILE_N; n++){
            // Step 4: write output
            int C_row = TILE_M * BLOCK_M * blockIdx.y + m * BLOCK_M + threadIdx.y;
            int C_col = TILE_N * BLOCK_N * blockIdx.x + n * BLOCK_N + threadIdx.x;
            if(C_row < M && C_col < N) C[C_row * N + C_col] = (acc[m][n] > 0) ? acc[m][n] : 0;
        }
    }

}

// Benchmark:
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

void benchmark_matmul_relu(int M, int N, int K, int warmup = 10, int iters = 100) {
    size_t bytes_A = static_cast<size_t>(M) * K * sizeof(float);
    size_t bytes_B = static_cast<size_t>(K) * N * sizeof(float);
    size_t bytes_C = static_cast<size_t>(M) * N * sizeof(float);

    std::vector<float> h_A(static_cast<size_t>(M) * K);
    std::vector<float> h_B(static_cast<size_t>(K) * N);
    std::vector<float> h_C_sep(static_cast<size_t>(M) * N);
    std::vector<float> h_C_pdl(static_cast<size_t>(M) * N);
    std::vector<float> h_C_fused(static_cast<size_t>(M) * N);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : h_A) v = dist(rng);
    for (auto& v : h_B) v = dist(rng);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));

    // Launch configurations
    dim3 mm_block(BLOCK_N, BLOCK_M);
    dim3 mm_grid(
        (N + TILE_N * BLOCK_N - 1) / (TILE_N * BLOCK_N),
        (M + TILE_M * BLOCK_M - 1) / (TILE_M * BLOCK_M)
    );
    dim3 relu_block(256); // 8 warps
    dim3 relu_grid(M);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    auto time_fn = [&](auto&& fn) -> float {
        for (int i = 0; i < warmup; ++i) fn();
        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaEventRecord(start, stream));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms / iters;
    };

    // 1. Two Separate Launches (matmul -> relu)
    float ms_sep = time_fn([&]() {
        matmul<<<mm_grid, mm_block, 0, stream>>>(d_A, d_B, d_C, M, N, K);
        relu<<<relu_grid, relu_block, 0, stream>>>(d_C, N);
    });
    CUDA_CHECK(cudaMemcpy(h_C_sep.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));

    // 2. Two Separate Launches with PDL + CUDA Graph
    cudaLaunchConfig_t pdl_config = {};
    pdl_config.gridDim = relu_grid;
    pdl_config.blockDim = relu_block;
    pdl_config.dynamicSmemBytes = 0;
    pdl_config.stream = stream;

    cudaLaunchAttribute pdl_attr[1];
    pdl_attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl_attr[0].val.programmaticStreamSerializationAllowed = 1;
    pdl_config.attrs = pdl_attr;
    pdl_config.numAttrs = 1;

    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    matmul<<<mm_grid, mm_block, 0, stream>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaLaunchKernelEx(&pdl_config, relu, d_C, N));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    float ms_pdl_graph = time_fn([&]() {
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    });
    CUDA_CHECK(cudaMemcpy(h_C_pdl.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));

    // 3. Fused Kernel
    float ms_fused = time_fn([&]() {
        fused<<<mm_grid, mm_block, 0, stream>>>(d_A, d_B, d_C, M, N, K);
    });
    CUDA_CHECK(cudaMemcpy(h_C_fused.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));

    // Verification
    auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        float max_diff = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            max_diff = std::fmax(max_diff, std::fabs(a[i] - b[i]));
        }
        return max_diff;
    };

    float diff_pdl   = max_abs_diff(h_C_sep, h_C_pdl);
    float diff_fused = max_abs_diff(h_C_sep, h_C_fused);

    // Print results
    double flops = 2.0 * static_cast<double>(M) * N * K;
    auto to_tflops = [&](float ms) { return flops / (ms * 1e9); };

    printf("\n=== Benchmark: M=%d, N=%d, K=%d (warmup=%d, iters=%d) ===\n",
           M, N, K, warmup, iters);
    printf("%-28s | %10s | %10s | %9s | %10s\n",
           "Variant", "Avg (ms)", "TFLOP/s", "Speedup", "Max Diff");
    printf("-------------------------------------------------------------------------------\n");
    printf("%-28s | %10.4f | %10.2f | %8.2fx | %10.2e\n",
           "2 Separate Launches", ms_sep, to_tflops(ms_sep), 1.0f, 0.0f);
    printf("%-28s | %10.4f | %10.2f | %8.2fx | %10.2e\n",
           "2 Launches (PDL + Graph)", ms_pdl_graph, to_tflops(ms_pdl_graph),
           ms_sep / ms_pdl_graph, diff_pdl);
    printf("%-28s | %10.4f | %10.2f | %8.2fx | %10.2e\n",
           "Fused Kernel", ms_fused, to_tflops(ms_fused),
           ms_sep / ms_fused, diff_fused);

    // Cleanup
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

int main() {
    benchmark_matmul_relu(512, 512, 512);
    benchmark_matmul_relu(1024, 1024, 1024);
    benchmark_matmul_relu(4096, 4096, 4096);
    return 0;
}
