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

__global__ void assignClusters(float *data, float *centers, int *membership, int n, int m, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float min_dist = FLT_MAX;
    int min_idx = 0;

    for (int c = 0; c < k; c++) {
        float dist = 0;
        for (int d = 0; d < m; d++) {
            float diff = data[idx * m + d] - centers[c * m + d];
            dist += diff * diff;
        }
        if (dist < min_dist) {
            min_dist = dist;
            min_idx = c;
        }
    }
    membership[idx] = min_idx;
}

__global__ void updateCentersAtomic(float *data, int *membership, float *sums, int *counts, int n, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int c = membership[idx];
    atomicAdd(&counts[c], 1);
    for (int d = 0; d < m; d++) {
        atomicAdd(&sums[c * m + d], data[idx * m + d]);
    }
}

__global__ void finalizeCenters(float *centers, float *sums, int *counts, int m, int k) {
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

    float *h_data = (float*)malloc(data_size);
    float *h_centers_cpu = (float*)malloc(centers_size);
    float *h_centers_gpu = (float*)malloc(centers_size);
    int *h_membership = (int*)malloc(membership_size);
    int *h_counts_graph = (int*)malloc(counts_size);

    printf("================================================================================\n");
    printf("   LABORATORY WORK #2: K-MEANS CLUSTERING (CPU vs GPU PARALLEL IMPLEMENTATION)\n");
    printf("================================================================================\n\n");

    printf("[PHASE 0: SYSTEM INFO]\n");
    printf("--------------------------------------------------------------------------------\n");
    
    int devID = 0;
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDeviceProperties(&props, devID));
    
    printf("  [GPU] Device Name:        %s\n", props.name);
    printf("  [GPU] Compute Capability: %d.%d\n", props.major, props.minor);
    printf("  [GPU] Total Global Memory: %.2f GB\n", props.totalGlobalMem / 1024.0 / 1024.0 / 1024.0);
    printf("  [GPU] Shared Mem/Block:   %zu KB\n", props.sharedMemPerBlock / 1024);
    printf("  [GPU] Max Threads/Block:  %d\n", props.maxThreadsPerBlock);
    
    printf("\n[TASK PARAMETERS]\n");
    printf("--------------------------------------------------------------------------------\n");
    printf("  Objects (N):        %d\n", N);
    printf("  Attributes (M):     %d\n", M);
    printf("  Clusters (K):       %d\n", K);
    printf("  Max Iterations:     %d\n", MAX_ITER);
    printf("  Input Data Size:    %.2f MB\n", (double)data_size / 1024 / 1024);
    printf("\n");

    printf("[PHASE 1: INITIALIZATION]\n");
    printf("--------------------------------------------------------------------------------\n");
    printf("  > Generating random data...\n");
    
    srand((unsigned int)time(NULL));
    for (int i = 0; i < N * M; i++) {
        h_data[i] = (float)rand() / RAND_MAX * 100.0f;
    }
    
    printf("  > Selecting initial cluster centers...\n");
    for (int i = 0; i < K; i++) {
        for (int d = 0; d < M; d++) {
            float val = h_data[i * M + d];
            h_centers_cpu[i * M + d] = val;
            h_centers_gpu[i * M + d] = val;
        }
    }
    printf("  > Initialization complete.\n\n");

    printf("================================================================================\n");
    printf("   PHASE 2: CPU CALCULATION (SINGLE THREADED)\n");
    printf("================================================================================\n");
    
    printf("  > Starting CPU loop...\n");
    clock_t start_cpu = clock();
    kmeans_cpu(h_data, h_centers_cpu, h_membership);
    clock_t end_cpu = clock();
    double time_cpu = ((double)(end_cpu - start_cpu)) / CLOCKS_PER_SEC;
    printf("  > CPU Execution Time: %.5f seconds\n", time_cpu);
    printf("\n");

    printf("================================================================================\n");
    printf("   PHASE 3: GPU CALCULATION (CUDA PARALLEL)\n");
    printf("================================================================================\n");

    float *d_data, *d_centers, *d_sums;
    int *d_membership, *d_counts;

    printf("[STEP 3.1: MEMORY ALLOCATION]\n");
    CUDA_CHECK(cudaMalloc(&d_data, data_size));
    CUDA_CHECK(cudaMalloc(&d_centers, centers_size));
    CUDA_CHECK(cudaMalloc(&d_membership, membership_size));
    CUDA_CHECK(cudaMalloc(&d_sums, centers_size));
    CUDA_CHECK(cudaMalloc(&d_counts, counts_size));
    printf("  > GPU Memory allocated.\n");

    cudaEvent_t start_total, stop_total, start_mem, stop_mem;
    CUDA_CHECK(cudaEventCreate(&start_total));
    CUDA_CHECK(cudaEventCreate(&stop_total));
    CUDA_CHECK(cudaEventCreate(&start_mem));
    CUDA_CHECK(cudaEventCreate(&stop_mem));

    float time_memcpy_h2d = 0, time_kernel_total = 0, time_memcpy_d2h = 0;

    printf("\n[STEP 3.2: DATA TRANSFER (HOST -> DEVICE)]\n");
    CUDA_CHECK(cudaEventRecord(start_mem));
    CUDA_CHECK(cudaMemcpy(d_data, h_data, data_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centers, h_centers_gpu, centers_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop_mem));
    CUDA_CHECK(cudaEventSynchronize(stop_mem));
    CUDA_CHECK(cudaEventElapsedTime(&time_memcpy_h2d, start_mem, stop_mem));
    printf("  > Copy time (H2D): %.5f ms\n", time_memcpy_h2d);

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    int blocksForCenters = (K + threadsPerBlock - 1) / threadsPerBlock;

    printf("\n[STEP 3.3: KERNEL EXECUTION]\n");
    printf("  > Grid: %d blocks, Block: %d threads\n", blocksPerGrid, threadsPerBlock);
    printf("--------------------------------------------------------------------------------\n");

    CUDA_CHECK(cudaEventRecord(start_total));

    for (int iter = 0; iter < MAX_ITER; iter++) {
        assignClusters<<<blocksPerGrid, threadsPerBlock>>>(d_data, d_centers, d_membership, N, M, K);
        CUDA_CHECK(cudaGetLastError());
        
        CUDA_CHECK(cudaMemset(d_sums, 0, centers_size));
        CUDA_CHECK(cudaMemset(d_counts, 0, counts_size));
        
        updateCentersAtomic<<<blocksPerGrid, threadsPerBlock>>>(d_data, d_membership, d_sums, d_counts, N, M);
        CUDA_CHECK(cudaGetLastError());
        
        finalizeCenters<<<blocksForCenters, threadsPerBlock>>>(d_centers, d_sums, d_counts, M, K);
        CUDA_CHECK(cudaGetLastError());
        
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_counts_graph, d_counts, counts_size, cudaMemcpyDeviceToHost));
        
        printf("  ITERATION %2d/%d\n", iter + 1, MAX_ITER);
        printGraph(h_counts_graph, K);
        printf("--------------------------------------------------------------------------------\n");
    }

    CUDA_CHECK(cudaEventRecord(stop_total));
    CUDA_CHECK(cudaEventSynchronize(stop_total));
    CUDA_CHECK(cudaEventElapsedTime(&time_kernel_total, start_total, stop_total));
    printf("\n  > Total Kernel Execution Time: %.5f ms\n", time_kernel_total);

    printf("\n[STEP 3.4: DATA TRANSFER (DEVICE -> HOST)]\n");
    CUDA_CHECK(cudaEventRecord(start_mem));
    CUDA_CHECK(cudaMemcpy(h_centers_gpu, d_centers, centers_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_membership, d_membership, membership_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop_mem));
    CUDA_CHECK(cudaEventSynchronize(stop_mem));
    CUDA_CHECK(cudaEventElapsedTime(&time_memcpy_d2h, start_mem, stop_mem));
    printf("  > Copy time (D2H): %.5f ms\n", time_memcpy_d2h);
    printf("\n");

    printf("[EXPORT] Saving results to 'kmeans_results.csv'...\n");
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
        printf("  > File saved successfully.\n");
    } else {
        printf("  > Error writing file.\n");
    }

    printf("\n================================================================================\n");
    printf("   FINAL RESULTS & ANALYSIS\n");
    printf("================================================================================\n");

    printf("\n[TIMING BREAKDOWN]\n");
    printf("--------------------------------------------------------------------------------\n");
    printf("  %-25s %12s\n", "Description", "Time (sec)");
    printf("  %-25s %12.5f\n", "1. CPU Execution", time_cpu);
    printf("  %-25s %12.5f\n", "2. GPU Kernels Only", time_kernel_total / 1000.0);
    printf("  %-25s %12.5f\n", "3. GPU Memory Copy (H2D)", time_memcpy_h2d / 1000.0);
    printf("  %-25s %12.5f\n", "4. GPU Memory Copy (D2H)", time_memcpy_d2h / 1000.0);
    
    double total_gpu_time_sec = (time_kernel_total + time_memcpy_h2d + time_memcpy_d2h) / 1000.0;
    printf("  %-25s %12.5f\n", "5. GPU Total Time", total_gpu_time_sec);
    
    printf("\n[PERFORMANCE SPEEDUP]\n");
    printf("--------------------------------------------------------------------------------\n");
    printf("  %-25s %12.2fx\n", "Speedup (Kernel Only)", time_cpu / (time_kernel_total / 1000.0));
    printf("  %-25s %12.2fx\n", "Speedup (Total GPU)", time_cpu / total_gpu_time_sec);

    printf("\n[VERIFICATION]\n");
    printf("--------------------------------------------------------------------------------\n");
    double total_diff = 0;
    for (int c = 0; c < K; c++) {
        for (int d = 0; d < M; d++) {
            double diff = fabs(h_centers_cpu[c * M + d] - h_centers_gpu[c * M + d]);
            total_diff += diff;
        }
    }
    double avg_diff = total_diff / (K * M);
    
    if (avg_diff < 0.01) { 
        printf("  Status: SUCCESS (Avg Diff: %.6f)\n", avg_diff);
    } else {
        printf("  Status: WARNING (Avg Diff: %.6f)\n", avg_diff);
    }

    printf("\n[RESULT PREVIEW: CLUSTER CENTERS]\n");
    printf("--------------------------------------------------------------------------------\n");
    
    int w_id = 7; int w_val = 10;
    printf("  %-*s |", w_id, "Cluster");
    for (int d = 0; d < M; d++) {
        char header[20];
        sprintf(header, "Attr %d", d + 1);
        printf(" %*s |", w_val, header);
    }
    printf("\n");

    printf("  %-*s |", w_id, "-------");
    for (int d = 0; d < M; d++) {
        printf(" %*s |", w_val, "----------");
    }
    printf("\n");

    for (int c = 0; c < K; c++) {
        printf("  %-*d |", w_id, c + 1);
        for (int d = 0; d < M; d++) {
            printf(" %*.2f |", w_val, h_centers_gpu[c * M + d]);
        }
        printf("\n");
    }
    printf("\n================================================================================\n");
    printf("   PROGRAM FINISHED SUCCESSFULLY\n");
    printf("================================================================================\n");

    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_centers));
    CUDA_CHECK(cudaFree(d_membership));
    CUDA_CHECK(cudaFree(d_sums));
    CUDA_CHECK(cudaFree(d_counts));
    free(h_data);
    free(h_centers_cpu);
    free(h_centers_gpu);
    free(h_membership);
    free(h_counts_graph);

    return 0;
}