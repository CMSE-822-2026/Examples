#include <cuda_runtime.h>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>

/* 
 * =============================================================================
 * TEMPLATED KERNELS
 * =============================================================================
 */

// SCENARIO 0: Data Reuse (Register Tiling)
// This is not a matrix multiplicaiton kernel, but it illustrates 
// the concept of reusing data from the registers.
// WPT: Work per thread
template<int WPT>
__global__ void dataReuseKernel(float* A, float* B, float* C) {
    extern __shared__ float b_tile[]; 
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // We create an array that will store the result of a single thread.
    // Initialize its values to 0.
    float accum[WPT];
    #pragma unroll
    for(int i = 0; i < WPT; i++) accum[i] = 0.0f;

    // First, copy WPT elements from B into 
    for(int i = 0; i < WPT; i++) {
        b_tile[tid + i * blockDim.x] = B[bid * blockDim.x * WPT + tid + i * blockDim.x];
    }
    __syncthreads();

    // Data Reuse: One load from A into a register, used WPT times
    float a_reg = A[bid]; 

    // Multiply our data stored in registers and accumulate
    #pragma unroll
    for(int i = 0; i < WPT; i++) {
        accum[i] += a_reg * b_tile[tid + i];
    }

    // Put back in global memory
    for(int i = 0; i < WPT; i++) {
        C[bid * blockDim.x * WPT + tid + i * blockDim.x] = accum[i];
    }
}

// SCENARIOS 1, 2, 3: Hardware Architecture
template<int SpillSize, int SStride, int GStride>
__global__ void hardwareStressKernel(float* in, float* out) {
    // 1. Register Spills
    // We use a large array and access it with a dynamic index to force 
    // it into Local Memory (DRAM) instead of registers.
    float spill_buffer[SpillSize];
    for(int i = 0; i < SpillSize; i++) {
        spill_buffer[i] = in[(threadIdx.x + i) % 1024] + (float)i;
    }

    // 2. Bank Conflicts.
    // This one is tricky since there are a lot of indices to keep track of. 

    // This is a flattened square array
    __shared__ float smem[32 * 32]; 

    // Here's where the bank conflict happens:
    // With SStride = 32, bank_idx is different for multiple threads in a block
    // With SStride = 1, bank_idx is the same (modulo 32)
    int bank_idx = (threadIdx.x * SStride) % (32 * 32);

    // Now we write into shared memory. In the first scenario, the location is the 
    // same modulo 32: our write gets serialized. 
    smem[bank_idx] = spill_buffer[0];
    __syncthreads();

    // 3. Cache Lines / Coalescing
    // With GStride = 1, our threads will all read memory locations adjacent on the 
    // array. With GStride = 32, their reads are far apart and on different cache lines
    int global_idx = (blockIdx.x * blockDim.x + threadIdx.x) * GStride;
    
    // Dynamic access to the spill buffer to prevent optimization.
    // This is the second readon responsible for spilling. 
    int dynamic_idx = (int)in[threadIdx.x % 1024] % SpillSize; 
    if (dynamic_idx < 0) dynamic_idx = 0;

    out[threadIdx.x] = smem[bank_idx] + in[global_idx % 1024] + spill_buffer[dynamic_idx];
}

/* 
 * =============================================================================
 * BENCHMARKING UTILITIES
 * =============================================================================
 */

__global__ void init_data(float* data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) data[idx] = (float)(idx % 100);
}

struct BenchResult {
    std::string name;
    float bad_ms;
    float good_ms;
};

float time_kernel(void (*func)()) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // Warmup
    func();
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for(int i=0; i<10; i++) func(); // Average over 10 runs
    cudaEventRecord(stop);
    
    cudaEventSynchronize(stop);
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / 10.0f;
}

/* 
 * =============================================================================
 * MAIN DRIVER
 * =============================================================================
 */

// Global pointers for convenience in the functional wrappers
float *d_A, *d_B, *d_C;
const int threads = 256;
const int blocks = 1024;

void run_data_reuse_bad()  { dataReuseKernel<1><<<blocks, threads, threads*1*4>>>(d_A, d_B, d_C); }
void run_data_reuse_good() { dataReuseKernel<16><<<blocks, threads, threads*16*4>>>(d_A, d_B, d_C); }

void run_spill_bad()       { hardwareStressKernel<1024, 1, 1><<<blocks, threads>>>(d_A, d_C); }
void run_spill_good()      { hardwareStressKernel<16, 1, 1><<<blocks, threads>>>(d_A, d_C); }

void run_bank_bad()        { hardwareStressKernel<16, 32, 1><<<blocks, threads>>>(d_A, d_C); }
void run_bank_good()       { hardwareStressKernel<16, 1, 1><<<blocks, threads>>>(d_A, d_C); }

void run_cache_bad()       { hardwareStressKernel<16, 1, 32><<<blocks, threads>>>(d_A, d_C); }
void run_cache_good()      { hardwareStressKernel<16, 1, 1><<<blocks, threads>>>(d_A, d_C); }

int main() {
    size_t sz = 1024 * 1024 * 64;
    cudaMalloc(&d_A, sz);
    cudaMalloc(&d_B, sz);
    cudaMalloc(&d_C, sz);

    init_data<<<blocks * 16, threads>>>(d_A, sz / sizeof(float));
    cudaDeviceSynchronize();

    std::vector<BenchResult> results;

    std::cout << "Benchmarking hardware scenarios..." << std::endl;
    
    results.push_back({"Data Reuse (Reg Tiling)", time_kernel(run_data_reuse_bad), time_kernel(run_data_reuse_good)});
    results.push_back({"Register Spills",         time_kernel(run_spill_bad),      time_kernel(run_spill_good)});
    results.push_back({"Bank Conflicts",          time_kernel(run_bank_bad),       time_kernel(run_bank_good)});
    results.push_back({"Cache Lines (Coalescing)",time_kernel(run_cache_bad),      time_kernel(run_cache_good)});

    // Print Results Table
    std::cout << "\n" << std::setw(30) << std::left << "Concept" 
              << std::setw(15) << "Bad (ms)" 
              << std::setw(15) << "Good (ms)" 
              << std::setw(15) << "Speedup" << std::endl;
    std::cout << std::string(75, '-') << std::endl;

    for (const auto& r : results) {
        float speedup = r.bad_ms / r.good_ms;
        std::cout << std::setw(30) << std::left << r.name 
                  << std::setw(15) << std::fixed << std::setprecision(4) << r.bad_ms 
                  << std::setw(15) << r.good_ms 
                  << std::setw(15) << std::setprecision(2) << speedup << "x" << std::endl;
    }

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    return 0;
}
