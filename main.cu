// ============================================================================
// main.cu —— benchmark 主程序
//
// 做什么：
//   1. 分配并初始化 4096×4096 的 A、B
//   2. 依次跑五个 GEMM kernel + cuBLAS，用 cudaEvent 计时
//   3. 正确性检查：每个版本和 cuBLAS 结果逐元素比对（容差 1e-3）
//   4. 跑 atomicAdd vs 树形归约，对比耗时
//   5. 输出 GFLOPS 表格和相对 cuBLAS / naive 的百分比
//
// 编译（Kaggle T4）：
//   nvcc -O3 -arch=sm_75 bench/main.cu src/gemm_kernels.cu src/reduce.cu \
//        -lcublas -o bench_gemm && ./bench_gemm
//
// 为什么用 cudaEvent 而不是 CPU 时钟：
//   kernel 启动是异步的，CPU 记的时间不包含 GPU 真正干活的时间。
//   cudaEvent 是 GPU 侧时间戳：Record(start) → 跑 kernel → Record(stop)
//   → ElapsedTime 才准。
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// ---- kernel 声明（实现在 src/gemm_kernels.cu、src/reduce.cu）----
// __global__ 函数本身就是外部链接，不需要 extern；加了 extern 部分 nvcc 版本会报错
__global__ void gemm_naive(const float*, const float*, float*, int, int, int);
__global__ void gemm_coalesced(const float*, const float*, float*, int, int, int);
__global__ void gemm_tiled(const float*, const float*, float*, int, int, int);
__global__ void gemm_regblock(const float*, const float*, float*, int, int, int);
__global__ void gemm_float4(const float*, const float*, float*, int, int, int);
__global__ void reduce_atomic(const float*, float*, int);
__global__ void reduce_tree(const float*, float*, int);

// ---------------------------------------------------------------------------
// CUDA / cuBLAS 错误检查宏
// 不加这个，一旦出错只有 "invalid configuration argument" 这种模糊提示，
// 定位要浪费半小时。
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                  \
    do {                                                                  \
        cudaError_t err = (call);                                         \
        if (err != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(err));         \
            exit(EXIT_FAILURE);                                           \
        }                                                                 \
    } while (0)

#define CUBLAS_CHECK(call)                                                \
    do {                                                                  \
        cublasStatus_t st = (call);                                       \
        if (st != CUBLAS_STATUS_SUCCESS) {                                \
            fprintf(stderr, "cuBLAS error %s:%d: status=%d\n",            \
                    __FILE__, __LINE__, (int)st);                         \
            exit(EXIT_FAILURE);                                           \
        }                                                                 \
    } while (0)

// 问题规模：4096×4096 单精度（简历里写的尺寸）
static const int M = 4096;
static const int N = 4096;
static const int K = 4096;

// 归约规模：1600 万元素（简历里写的数）
static const int REDUCE_N = 16000000;

// ---------------------------------------------------------------------------
// 正确性检查：got 和 want 逐元素比相对误差，> 1e-3 算 FAIL
// 单精度累加 4096 次，误差在 1e-3 量级属正常
// ---------------------------------------------------------------------------
static bool check(const float* got, const float* want, int n, const char* name) {
    double max_rel = 0.0;
    for (int i = 0; i < n; ++i) {
        double denom = fabs((double)want[i]) + 1e-6;
        double rel = fabs((double)got[i] - (double)want[i]) / denom;
        if (rel > max_rel) max_rel = rel;
    }
    bool ok = max_rel < 1e-3;
    printf("  %-14s max_rel_err = %.2e  %s\n",
           name, max_rel, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    printf("============================================================\n");
    printf(" GEMM Benchmark   %d x %d x %d   (FP32)\n", M, N, K);
    printf("============================================================\n");

    // ---- 分配设备内存 ----
    size_t bytesA = (size_t)M * K * sizeof(float);
    size_t bytesB = (size_t)K * N * sizeof(float);
    size_t bytesC = (size_t)M * N * sizeof(float);

    float *dA, *dB, *dC, *dCref;
    CUDA_CHECK(cudaMalloc(&dA, bytesA));
    CUDA_CHECK(cudaMalloc(&dB, bytesB));
    CUDA_CHECK(cudaMalloc(&dC, bytesC));
    CUDA_CHECK(cudaMalloc(&dCref, bytesC));

    // ---- 初始化：线性同余伪随机，固定种子，可复现（不依赖 cuRAND）----
    {
        float* hA = (float*)malloc(bytesA);
        float* hB = (float*)malloc(bytesB);
        unsigned int seed = 42;
        for (int i = 0; i < M * K; ++i) {
            seed = seed * 1664525u + 1013904223u;
            hA[i] = ((seed >> 16) & 0xFFFF) / 65536.0f - 0.5f;   // [-0.5, 0.5)
        }
        for (int i = 0; i < K * N; ++i) {
            seed = seed * 1664525u + 1013904223u;
            hB[i] = ((seed >> 16) & 0xFFFF) / 65536.0f - 0.5f;
        }
        CUDA_CHECK(cudaMemcpy(dA, hA, bytesA, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB, bytesB, cudaMemcpyHostToDevice));
        free(hA);
        free(hB);
    }

    // ---- cuBLAS：算参考结果 dCref ----
    // cuBLAS 是 column-major，row-major 的 C = A×B 等价于
    // cuBLAS 算 C^T = B^T × A^T，即传 (N, M, K, dB, N, dA, K, dCref, N)
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    {
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasSgemm(handle,
                                 CUBLAS_OP_N, CUBLAS_OP_N,
                                 N, M, K,
                                 &alpha,
                                 dB, N,
                                 dA, K,
                                 &beta,
                                 dCref, N));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // ---- cudaEvent 计时工具 ----
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    // kernel 启动配置
    // L0/L2：block 32×32，grid 覆盖 ceil(M/32) × ceil(N/32)
    dim3 block32(32, 32);
    dim3 grid32((N + 31) / 32, (M + 31) / 32);

    // L3/L4：block 4×4 线程，每线程 8×8 → 一个 block 覆盖 32×32 输出
    dim3 block4(4, 4);
    dim3 grid4((N + 31) / 32, (M + 31) / 32);

    // L1：一维 block 256 线程，每线程 4 列，grid.y = M 行
    const int block1d = 256;
    const int grid1d_x = (N / 4 + block1d - 1) / block1d;
    const int grid1d_y = M;

    // GEMM FLOPs = 2×M×N×K（乘和加各算一次）
    const double flops = 2.0 * M * N * K;

    // 结果表
    struct Result { char name[32]; float ms; };
    Result res[8];
    int nres = 0;

    // 通用计时：预热 1 次 + 跑 10 次取平均
    // 用模板收 lambda，避免函数指针无法捕获的问题
    auto time_ms = [&](auto&& launch, int reps) -> float {
        launch();                                  // 预热，丢弃
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_start));
        for (int r = 0; r < reps; ++r) launch();
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float total = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total, ev_start, ev_stop));
        return total / reps;
    };

    auto record = [&](const char* name, float ms) {
        snprintf(res[nres].name, sizeof(res[0].name), "%s", name);
        res[nres].ms = ms;
        nres++;
        double gflops = flops / (ms * 1e-3) / 1e9;
        printf("  %-14s %8.3f ms   %8.1f GFLOPS\n", name, ms, gflops);
    };

    // ---- 五个 kernel + cuBLAS ----
    printf("\n--- GEMM kernels ---\n");

    record("L0 naive",
           time_ms([&]() { gemm_naive<<<grid32, block32>>>(dA, dB, dC, M, N, K); }, 10));

    record("L1 coalesced",
           time_ms([&]() { gemm_coalesced<<<dim3(grid1d_x, grid1d_y), block1d>>>(dA, dB, dC, M, N, K); }, 10));

    record("L2 tiled",
           time_ms([&]() { gemm_tiled<<<grid32, block32>>>(dA, dB, dC, M, N, K); }, 10));

    record("L3 regblock",
           time_ms([&]() { gemm_regblock<<<grid4, block4>>>(dA, dB, dC, M, N, K); }, 10));

    record("L4 float4",
           time_ms([&]() { gemm_float4<<<grid4, block4>>>(dA, dB, dC, M, N, K); }, 10));

    record("cuBLAS",
           time_ms([&]() {
               const float alpha = 1.0f, beta = 0.0f;
               cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                           N, M, K, &alpha, dB, N, dA, K, &beta, dCref, N);
           }, 10));

    // ---- 正确性：每个 kernel 和 cuBLAS 参考比 ----
    printf("\n--- Correctness vs cuBLAS ---\n");
    {
        float* hGot = (float*)malloc(bytesC);
        float* hRef = (float*)malloc(bytesC);
        CUDA_CHECK(cudaMemcpy(hRef, dCref, bytesC, cudaMemcpyDeviceToHost));

        auto verify = [&](const char* name, auto&& launch) {
            launch();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hGot, dC, bytesC, cudaMemcpyDeviceToHost));
            check(hGot, hRef, M * N, name);
        };

        verify("L0 naive",      [&]() { gemm_naive<<<grid32, block32>>>(dA, dB, dC, M, N, K); });
        verify("L1 coalesced",  [&]() { gemm_coalesced<<<dim3(grid1d_x, grid1d_y), block1d>>>(dA, dB, dC, M, N, K); });
        verify("L2 tiled",      [&]() { gemm_tiled<<<grid32, block32>>>(dA, dB, dC, M, N, K); });
        verify("L3 regblock",   [&]() { gemm_regblock<<<grid4, block4>>>(dA, dB, dC, M, N, K); });
        verify("L4 float4",     [&]() { gemm_float4<<<grid4, block4>>>(dA, dB, dC, M, N, K); });

        free(hGot);
        free(hRef);
    }

    // ---- 归约 benchmark ----
    printf("\n============================================================\n");
    printf(" Reduce Benchmark   n = %d\n", REDUCE_N);
    printf("============================================================\n");

    float* dIn;
    size_t inBytes = (size_t)REDUCE_N * sizeof(float);
    CUDA_CHECK(cudaMalloc(&dIn, inBytes));
    {
        float* hIn = (float*)malloc(inBytes);
        unsigned int seed = 7;
        for (int i = 0; i < REDUCE_N; ++i) {
            seed = seed * 1664525u + 1013904223u;
            hIn[i] = ((seed >> 16) & 0xFFFF) / 65536.0f;
        }
        CUDA_CHECK(cudaMemcpy(dIn, hIn, inBytes, cudaMemcpyHostToDevice));
        free(hIn);
    }

    float ms_atomic = 0.0f, ms_tree = 0.0f;

    // atomicAdd：所有线程抢一个地址
    {
        float* dOut;
        CUDA_CHECK(cudaMalloc(&dOut, sizeof(float)));
        int blocks = (REDUCE_N + 255) / 256;

        ms_atomic = time_ms([&]() {
            CUDA_CHECK(cudaMemset(dOut, 0, sizeof(float)));   // atomicAdd 需先清零
            reduce_atomic<<<blocks, 256>>>(dIn, dOut, REDUCE_N);
        }, 5);

        printf("  %-14s %8.3f ms\n", "atomicAdd", ms_atomic);
        CUDA_CHECK(cudaFree(dOut));
    }

    // 树形归约：两轮（第一轮 256 块部分和，第二轮归成 1 个）
    {
        const int blocks1 = 256;
        float *dOut1, *dOut2;
        CUDA_CHECK(cudaMalloc(&dOut1, blocks1 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dOut2, sizeof(float)));

        ms_tree = time_ms([&]() {
            reduce_tree<<<blocks1, 256>>>(dIn, dOut1, REDUCE_N);
            reduce_tree<<<1, 256>>>(dOut1, dOut2, blocks1);
        }, 5);

        printf("  %-14s %8.3f ms\n", "tree reduce", ms_tree);
        CUDA_CHECK(cudaFree(dOut1));
        CUDA_CHECK(cudaFree(dOut2));
    }

    if (ms_atomic > 0 && ms_tree > 0)
        printf("\n  Speedup: %.1fx\n", ms_atomic / ms_tree);

    // ---- 汇总：相对 cuBLAS 和 naive ----
    printf("\n============================================================\n");
    printf(" Summary\n");
    printf("============================================================\n");
    {
        float ms_blas = 0.0f, ms_naive = 0.0f;
        for (int i = 0; i < nres; ++i) {
            if (strcmp(res[i].name, "cuBLAS") == 0)   ms_blas  = res[i].ms;
            if (strcmp(res[i].name, "L0 naive") == 0) ms_naive = res[i].ms;
        }
        for (int i = 0; i < nres; ++i) {
            if (strcmp(res[i].name, "cuBLAS") == 0) continue;
            double pct_cublas  = ms_blas  / res[i].ms * 100.0;   // 越接近 100 越好
            double vs_naive    = ms_naive / res[i].ms;           // 越大越快
            printf("  %-14s  %6.1f%% of cuBLAS   %6.2fx vs naive\n",
                   res[i].name, pct_cublas, vs_naive);
        }
    }

    // ---- 清理 ----
    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dCref));
    CUDA_CHECK(cudaFree(dIn));

    printf("\nDone.\n");
    return 0;
}
