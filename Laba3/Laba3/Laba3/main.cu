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

void printGraph(int *counts, int k) {
    int max_val = 0;
    for(int i=0; i<k; i++) if(counts[i] > max_val) max_val = counts[i];

    for (int i = 0; i < k; i++) {
        printf("  C%d [", i+1);
        int len = (int)((float)counts[i] / max_val * 30.0f);
        for (int j = 0; j < 30; j++) {
            if (j < len) printf("#");
            else printf(" ");
        }
        printf("] %d\n", counts[i]);
    }
}

int main() {
    size_t data_size = N * M * sizeof(float);
    size_t centers_size = K * M * sizeof(float);
    size_t membership_size = N * sizeof(int);
    size_t counts_size = K * sizeof(int);

    printf("================================================================================\n");
    printf("   LABORATORY WORK #3: K-MEANS (OPTIMIZED MEMORY + VISUAL GRAPH)\n");
    printf("================================================================================\n\n");

    int devID = 0;
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDeviceProperties(&props, devID));
    printf("[System Info] GPU: %s (Compute %d.%d)\n", props.name, props.major, props.minor);

    printf("[Init] Allocating Pinned Memory on Host...\n");
    float *h_data, *h_centers_cpu, *h_centers_gpu;
    int *h_membership, *h_counts_graph;
    
    CUDA_CHECK(cudaMallocHost(&h_data, data_size));
    CUDA_CHECK(cudaMallocHost(&h_centers_cpu, centers_size));
    CUDA_CHECK(cudaMallocHost(&h_centers_gpu, centers_size));
    CUDA_CHECK(cudaMallocHost(&h_membership, membership_size));
    CUDA_CHECK(cudaMallocHost(&h_counts_graph, counts_size));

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

    printf("\n[Phase 2] GPU Execution (Optimized Kernels)...\n");

    float *d_data, *d_sums, *d_centers;
    int *d_membership, *d_counts;

    CUDA_CHECK(cudaMalloc(&d_data, data_size));
    CUDA_CHECK(cudaMalloc(&d_centers, centers_size));
    CUDA_CHECK(cudaMalloc(&d_membership, membership_size));
    CUDA_CHECK(cudaMalloc(&d_sums, centers_size));
    CUDA_CHECK(cudaMalloc(&d_counts, counts_size));

    printf("  > Copying data H2D...\n");
    CUDA_CHECK(cudaMemcpy(d_data, h_data, data_size, cudaMemcpyHostToDevice));

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    int blocksForCenters = (K + threadsPerBlock - 1) / threadsPerBlock;
    size_t shared_mem_size = K * M * sizeof(float) + K * sizeof(int);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float time_kernel_total = 0;
    
    printf("  > Starting Loop (Visualizing iterations)...\n");
    printf("------------------------------------------------------------\n");

    CUDA_CHECK(cudaEventRecord(start));

    for (int iter = 0; iter < MAX_ITER; iter++) {
        CUDA_CHECK(cudaMemcpyToSymbol(d_centers_const, h_centers_gpu, centers_size));

        assignClustersOptimized<<<blocksPerGrid, threadsPerBlock>>>(d_data, d_membership, N, M, K);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemset(d_sums, 0, centers_size));
        CUDA_CHECK(cudaMemset(d_counts, 0, counts_size));

        calcSumsOptimized<<<blocksPerGrid, threadsPerBlock, shared_mem_size>>>(
            d_data, d_membership, d_sums, d_counts, N, M, K
        );
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(h_counts_graph, d_counts, counts_size, cudaMemcpyDeviceToHost));
        
        printf("  ITERATION %2d/%d\n", iter + 1, MAX_ITER);
        printGraph(h_counts_graph, K);
        printf("------------------------------------------------------------\n");

        updateCenters<<<blocksForCenters, threadsPerBlock>>>(d_centers, d_sums, d_counts, M, K);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(h_centers_gpu, d_centers, centers_size, cudaMemcpyDeviceToHost));
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&time_kernel_total, start, stop));
    printf("\n  > GPU Kernel Loop Time: %.5f sec\n", time_kernel_total / 1000.0);

    CUDA_CHECK(cudaMemcpy(h_membership, d_membership, membership_size, cudaMemcpyDeviceToHost));

    printf("\n[Export] Saving results to 'kmeans_results.csv'...\n");
    FILE *f = fopen("kmeans_results.csv", "w");
    if (f) {
        for (int d = 0; d < M; d++) fprintf(f, "Attr%d%c", d+1, (d == M-1) ? ',' : ',');
        fprintf(f, "Cluster\n");

        for (int i = 0; i < N; i++) {
            for (int d = 0; d < M; d++) {
                fprintf(f, "%.4f,", h_data[i * M + d]);
            }
            fprintf(f, "%d\n", h_membership[i]);
        }
        fclose(f);
        printf("  > File 'kmeans_results.csv' saved successfully.\n");
    } else {
        printf("  > Error writing file.\n");
    }

    printf("\n================================================================================\n");
    printf("   RESULTS\n");
    printf("================================================================================\n");
    printf("  CPU Time:           %10.5f sec\n", time_cpu);
    printf("  GPU Time (Kernels): %10.5f sec\n", time_kernel_total / 1000.0);
    printf("  Speedup:            %10.2fx\n", time_cpu / (time_kernel_total / 1000.0));

    double total_diff = 0;
    for (int c = 0; c < K; c++) {
        for (int d = 0; d < M; d++) {
            total_diff += fabs(h_centers_cpu[c * M + d] - h_centers_gpu[c * M + d]);
        }
    }
    printf("  Verification: Avg Diff %.6f\n", total_diff / (K * M));
    printf("\nHint: Run 'python plot_graph.py' to visualize the saved data.\n");

    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_centers));
    CUDA_CHECK(cudaFree(d_membership));
    CUDA_CHECK(cudaFree(d_sums));
    CUDA_CHECK(cudaFree(d_counts));
    
    CUDA_CHECK(cudaFreeHost(h_data));
    CUDA_CHECK(cudaFreeHost(h_centers_cpu));
    CUDA_CHECK(cudaFreeHost(h_centers_gpu));
    CUDA_CHECK(cudaFreeHost(h_membership));
    CUDA_CHECK(cudaFreeHost(h_counts_graph));

    return 0;
}