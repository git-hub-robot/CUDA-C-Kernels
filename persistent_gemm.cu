constexpr int BLOCK_M = 16;
constexpr int BLOCK_N = 16;
constexpr int BLOCK_K = 16;
constexpr int TILE_M = 8;
constexpr int TILE_N = 8;

__global__
void gemm(float* A, float* B, float* C, int M, int N, int K){
    // Grid Launch: (any number of blocks you want, )
    // Block Launch: (BLOCK_N, BLOCK_M) <-- cartesian

    // Initialize SMEM:
    __shared__ float A_smem[BLOCK_M * TILE_M][BLOCK_K];
    __shared__ float B_smem[BLOCK_K][BLOCK_N * TILE_N];

    int blocksM = (M + BLOCK_M * TILE_M - 1) / (BLOCK_M * TILE_M);
    int blocksN = (N + BLOCK_N * TILE_N - 1) / (BLOCK_N * TILE_N);
    int totalBlocks = blocksM * blocksN;
    for(int blockId = blockIdx.x; blockId < totalBlocks; blockId += gridDim.x){
        int bIdx = blockId % blocksN;
        int bIdy = blockId / blocksN;

        // Initialize accumulator outside the loop 
        float acc[TILE_M][TILE_N] = {0.0f};

        // Walk along K dimension, by BLOCK_K
        for(int k_start = 0; k_start < K; k_start += BLOCK_K){
            // Load to SMEM.
            // Loading to A_smem:
            for(int m = threadIdx.y; m < BLOCK_M * TILE_M; m += BLOCK_M){
                for(int k = threadIdx.x; k < BLOCK_K; k += BLOCK_N){
                    int m_global = m + bIdy * (BLOCK_M * TILE_M);
                    int k_global = k + k_start;
                    A_smem[m][k] = (m_global < M && k_global < K) ? 
                                    A[m_global * K + k_global] : 
                                    0.0f;
                }
            }

            // Loading to B_smem:
            for(int k = threadIdx.y; k < BLOCK_K; k += BLOCK_M){
                for(int n = threadIdx.x; n < BLOCK_N * TILE_N; n += BLOCK_N){
                    int k_global = k_start + k;
                    int n_global = n + bIdx * (BLOCK_N * TILE_N);
                    B_smem[k][n] = (k_global < K && n_global < N) ?
                                    B[k_global * N + n_global] :
                                    0.0f;
                }
            }

            __syncthreads();
            // Sync before we accumulate the [TILE_M, TILE_N] tile in registers
            float A_reg[TILE_M];
            float B_reg[TILE_N];
            for(int k = 0; k < BLOCK_K; k++){
                // Load values to registers
                // A register:
                for(int m = 0; m < TILE_M; m++){
                    A_reg[m] = A_smem[threadIdx.y + m * BLOCK_M][k];
                }
                // B register:
                for(int n = 0; n < TILE_N; n++){
                    B_reg[n] = B_smem[k][threadIdx.x + n * BLOCK_N];
                }

                // Accumulate:
                for(int m = 0; m < TILE_M; m++){
                    for(int n = 0; n < TILE_N; n++){
                        acc[m][n] += A_reg[m] * B_reg[n];
                    }
                }
            }
            __syncthreads();
            // sync threads to make sure all threads finished SMEM -> register transfer + accumulation
            // before overwriting SMEM again.
        }

        for(int m = 0; m < TILE_M; m++){
            for(int n = 0; n < TILE_N; n++){
                int global_m = threadIdx.y + m * BLOCK_M + bIdy * (BLOCK_M * TILE_M);
                int global_n = threadIdx.x + n * BLOCK_N + bIdx * (BLOCK_N * TILE_N);
                if(global_m < M && global_n < N) C[global_m * N + global_n] = acc[m][n];
            }
        }
    }
}