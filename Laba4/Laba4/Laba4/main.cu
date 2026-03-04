#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <float.h>
#include <cuda_runtime.h>

#define N 110000
#define M 6
#define K 7
#define MAX_ITER 20
#define NUM_STREAMS 4

#define CUDA_CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("[CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
}

__constant__ float d_centers_const[K * M];

void kmeans_cpu(float *data, float *centers, int *membership) {
    int *counts = (int*)calloc(K, sizeof(int));
    float *new_centers = (float*)calloc(K * M, sizeof(float));

    for (int iter = 0; iter < MAX_ITER; iter++) {
        for (int i = 0; i < N; i++) {
            float min_dist = FLT_MAX;
            int min_idx = 0;
            for (int c = 0; c < K; c++) {
                float dist = 0;
                for (int d = 0; d < M; d++) {
                    float diff = data[i * M + d] - centers[c * M + d];
                    dist += diff * diff;
                }
                if (dist < min_dist) {
                    min_dist = dist;
                    min_idx = c;
                }
            }
            membership[i] = min_idx;
        }

        memset(new_centers, 0, K * M * sizeof(float));
        memset(counts, 0, K * sizeof(int));

        for (int i = 0; i < N; i++) {
            int c = membership[i];
            counts[c]++;
            for (int d = 0; d < M; d++) {
                new_centers[c * M + d] += data[i * M + d];
            }
        }

        for (int c = 0; c < K; c++) {
            if (counts[c] > 0) {
                for (int d = 0; d < M; d++) {
                    centers[c * M + d] = new_centers[c * M + d] / counts[c];
                }
            }
        }
    }
    free(counts);
    free(new_centers);
}

__global__ void assignClustersOptimized(float *data, int *membership, int n, int m, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float min_dist = FLT_MAX;
    int min_idx = 0;

    for (int c = 0; c < k; c++) {
        float dist = 0;
        for (int d = 0; d < m; d++) {
            float diff = data[idx * m + d] - d_centers_const[c * m + d];
            dist += diff * diff;
        }
        if (dist < min_dist) {
            min_dist = dist;
            min_idx = c;
        }
    }
    membership[idx] = min_idx;
}

__global__ void calcSumsOptimized(float *data, int *membership, float *g_sums, int *g_counts, int n, int m, int k) {
    extern __shared__ char shared_mem[];
    float* s_sums = (float*)shared_mem;
    int* s_counts = (int*)(shared_mem + K * M * sizeof(float));

    int tid = threadIdx.x;
    int blockSize = blockDim.x;
    
    if (tid < K * M) s_sums[tid] = 0.0f;
    if (tid < K) s_counts[tid] = 0;
    __syncthreads();

    int idx = blockIdx.x * blockSize + tid;

    if (idx < n) {
        int c = membership[idx];
        atomicAdd(&s_counts[c], 1);
        for (int d = 0; d < m; d++) {
            atomicAdd(&s_sums[c * m + d], data[idx * m + d]);
        }
    }
    __syncthreads();

    if (tid < K * M) atomicAdd(&g_sums[tid], s_sums[tid]);
    if (tid < K) atomicAdd(&g_counts[tid], s_counts[tid]);
}

__global__ void updateCenters(float *centers, float *sums, int *counts, int m, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < k) {
        int cnt = counts[idx];
        if (cnt > 0) {
            for (int d = 0; d < m; d++) {
                centers[idx * m + d] = sums[idx * m + d] / cnt;
            }
        }
    }
}

int main() {
    size_t data_size = N * M * sizeof(float);
    size_t centers_size = K * M * sizeof(float);
    size_t membership_size = N * sizeof(int);
    size_t counts_size = K * sizeof(int);

    size_t chunk_data_size = data_size / NUM_STREAMS;
    size_t chunk_mem_size = membership_size / NUM_STREAMS;
    int chunk_n = N / NUM_STREAMS;

    printf("================================================================================\n");
    printf("   LABORATORY WORK #4: K-MEANS (CUDA STREAMS CONCURRENCY)\n");
    printf("================================================================================\n\n");

    int devID = 0;
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDeviceProperties(&props, devID));
    printf("[System Info] GPU: %s (Compute %d.%d)\n", props.name, props.major, props.minor);

    if (props.asyncEngineCount == 0) {
        printf("[Warning] Device does not support Overlap (Copy + Compute)!\n");
    } else {
        printf("[Info] Device supports Overlap (Async Engines: %d). Streams will be effective.\n", props.asyncEngineCount);
    }

    float *h_data, *h_centers_cpu, *h_centers_gpu;
    int *h_membership;
    
    CUDA_CHECK(cudaMallocHost(&h_data, data_size));
    CUDA_CHECK(cudaMallocHost(&h_centers_cpu, centers_size));
    CUDA_CHECK(cudaMallocHost(&h_centers_gpu, centers_size));
    CUDA_CHECK(cudaMallocHost(&h_membership, membership_size));

    srand((unsigned int)time(NULL));
    for (int i = 0; i < N * M; i++) h_data[i] = (float)rand() / RAND_MAX * 100.0f;
    for (int i = 0; i < K; i++) {
        for (int d = 0; d < M; d++) {
            h_centers_cpu[i * M + d] = h_data[i * M + d];
            h_centers_gpu[i * M + d] = h_data[i * M + d];
        }
    }
    
    printf("\n[Phase 1] CPU Execution...\n");
    clock_t start_cpu = clock();
    kmeans_cpu(h_data, h_centers_cpu, h_membership);
    clock_t end_cpu = clock();
    double time_cpu = ((double)(end_cpu - start_cpu)) / CLOCKS_PER_SEC;
    printf("  > CPU Time: %.5f sec\n", time_cpu);

    printf("\n[Phase 2] GPU Execution (Streams Mode)...\n");

    float *d_data[NUM_STREAMS];
    int *d_membership[NUM_STREAMS];
    
    float *d_sums, *d_centers;
    int *d_counts;

    for (int i = 0; i < NUM_STREAMS; i++) {
        CUDA_CHECK(cudaMalloc(&d_data[i], chunk_data_size));
        CUDA_CHECK(cudaMalloc(&d_membership[i], chunk_mem_size));
    }
    
    CUDA_CHECK(cudaMalloc(&d_centers, centers_size));
    CUDA_CHECK(cudaMalloc(&d_sums, centers_size));
    CUDA_CHECK(cudaMalloc(&d_counts, counts_size));

    cudaStream_t streams[NUM_STREAMS];
    for (int i = 0; i < NUM_STREAMS; i++) {
        CUDA_CHECK(cudaStreamCreate(&streams[i]));
    }

    int threadsPerBlock = 256;
    int blocksPerGrid = (chunk_n + threadsPerBlock - 1) / threadsPerBlock;
    int blocksForCenters = (K + threadsPerBlock - 1) / threadsPerBlock;
    size_t shared_mem_size = K * M * sizeof(float) + K * sizeof(int);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float time_kernel_total = 0;
    
    printf("  > Starting Concurrent Loop...\n");
    printf("------------------------------------------------------------\n");

    CUDA_CHECK(cudaEventRecord(start));

    for (int iter = 0; iter < MAX_ITER; iter++) {
        CUDA_CHECK(cudaMemcpyToSymbol(d_centers_const, h_centers_gpu, centers_size));

        CUDA_CHECK(cudaMemset(d_sums, 0, centers_size));
        CUDA_CHECK(cudaMemset(d_counts, 0, counts_size));

        for (int s = 0; s < NUM_STREAMS; s++) {
            float *h_data_chunk = h_data + s * chunk_n * M;
            int *h_mem_chunk = h_membership + s * chunk_n;

            CUDA_CHECK(cudaMemcpyAsync(d_data[s], h_data_chunk, chunk_data_size, cudaMemcpyHostToDevice, streams[s]));

            assignClustersOptimized<<<blocksPerGrid, threadsPerBlock, 0, streams[s]>>>(d_data[s], d_membership[s], chunk_n, M, K);
            
            calcSumsOptimized<<<blocksPerGrid, threadsPerBlock, shared_mem_size, streams[s]>>>(
                d_data[s], d_membership[s], d_sums, d_counts, chunk_n, M, K
            );

            CUDA_CHECK(cudaMemcpyAsync(h_mem_chunk, d_membership[s], chunk_mem_size, cudaMemcpyDeviceToHost, streams[s]));
        }

        for (int s = 0; s < NUM_STREAMS; s++) {
            CUDA_CHECK(cudaStreamSynchronize(streams[s]));
        }

        updateCenters<<<blocksForCenters, threadsPerBlock>>>(d_centers, d_sums, d_counts, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_centers_gpu, d_centers, centers_size, cudaMemcpyDeviceToHost));
        
        printf("  Iteration %2d/%d completed.\r", iter + 1, MAX_ITER);
    }
    printf("\n");

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&time_kernel_total, start, stop));
    printf("  > GPU Total Loop Time: %.5f sec\n", time_kernel_total / 1000.0);

    printf("\n================================================================================\n");
    printf("   RESULTS\n");
    printf("================================================================================\n");
    printf("  CPU Time:           %10.5f sec\n", time_cpu);
    printf("  GPU Time (Streams): %10.5f sec\n", time_kernel_total / 1000.0);
    printf("  Speedup:            %10.2fx\n", time_cpu / (time_kernel_total / 1000.0));

    double total_diff = 0;
    for (int c = 0; c < K; c++) {
        for (int d = 0; d < M; d++) {
            total_diff += fabs(h_centers_cpu[c * M + d] - h_centers_gpu[c * M + d]);
        }
    }
    printf("  Verification: Avg Diff %.6f\n", total_diff / (K * M));

    for (int i = 0; i < NUM_STREAMS; i++) {
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
        CUDA_CHECK(cudaFree(d_data[i]));
        CUDA_CHECK(cudaFree(d_membership[i]));
    }
    CUDA_CHECK(cudaFree(d_sums));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_centers));
    
    CUDA_CHECK(cudaFreeHost(h_data));
    CUDA_CHECK(cudaFreeHost(h_centers_cpu));
    CUDA_CHECK(cudaFreeHost(h_centers_gpu));
    CUDA_CHECK(cudaFreeHost(h_membership));

    return 0;
}