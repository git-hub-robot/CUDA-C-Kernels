__global__
void sm(float* tensor, int num_cols){
    // Grid Launch: (num_rows, )
    // Block Launch: (32, )
    int row = blockIdx.x;
    float sum = 0;
    float maximum = -FLT_MAX;

    // Pass 1, find local max
    for(int col = threadIdx.x; col < num_cols; col += blockDim.x){
        float v = tensor[row * num_cols + col];
        float newMax = max(maximum, v);
        sum *= expf(maximum - newMax);
        sum += expf(v - newMax);
        maximum = newMax;
    }

    // Find global max using xor shfl
    float localMax = maximum;
    for(int i = 16; i > 0; i >>= 1){
        maximum = max(__shfl_xor_sync(0xFFFFFFFFu, maximum, i), maximum);
    }

    // Rescale sum with global max
    sum *= exp(localMax - maximum);

    // Add together
    for(int i = 16; i > 0; i >>= 1){
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, i);
    }

    // Pass 2, rescale and write output
    for(int col = threadIdx.x; col < num_cols; col += blockDim.x){
        float v = tensor[row * num_cols + col];
        v = expf(v-maximum)/sum;
        tensor[row * num_cols + col] = v;
    }
}