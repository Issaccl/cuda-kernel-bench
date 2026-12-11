// ============================================================================
// gemm_kernels.cu —— 单精度 GEMM 五级优化 kernel
//
// 做什么：
//   实现 C = A * B（A: M×K，B: K×N，C: M×N，全部 row-major，float 单精度）
//   的五个版本，从最慢的朴素实现逐步优化到接近 cuBLAS。
//
// 五级优化（对应简历）：
//   L0 naive      教科书写法，B 的访存不合并，最慢
//   L1 coalesced  每线程算 4 个连续列 + float4 写回，让访存合并
//   L2 tiled      共享内存 32×32 分块，全局读次数降为 1/32
//   L3 regblock   每线程算 8×8 输出，数据留在寄存器复用
//   L4 float4     搬入 shared 时用 float4 向量化，一次搬 4 个 float
//
// 使用约定：
//   所有 kernel 签名一致，benchmark 里循环调用对比。
//   K、N 建议取 4 的倍数（float4 对齐）；M/N 不是 block 尺寸倍数时
//   靠 kernel 内的护栏处理。
// ============================================================================

#include <cuda_runtime.h>

// 分块边长：32×32 float = 4 KB，A/B 两块共 8 KB，远小于 T4 的 48 KB shared
#define TILE 32

// L3/L4 每线程负责的输出子块边长（8×8 = 64 个累加器）
// 这是"寄存器分块"的核心旋钮：太大放不进寄存器，太小访存开销降不下来
#define REG_N 8

// ---------------------------------------------------------------------------
// L0：朴素版本
// 每个线程算 C 的一个元素，内层沿 K 累加。
//
// 慢在哪里：
//   线程 (row, col) 读 B[k*N + col]。相邻线程 col 相差 1，读的地址
//   相差 N×4 字节（N 是几千），一次内存事务取回的 32/128 字节里
//   只有 4 字节有效——带宽浪费 90% 以上。这就是"访存不合并"。
// ---------------------------------------------------------------------------
__global__ void gemm_naive(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C,
                           int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;   // 全局行
    int col = blockIdx.x * blockDim.x + threadIdx.x;   // 全局列

    if (row >= M || col >= N) return;                  // 越界护栏

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
        // A 按行读：相邻线程读同一地址（广播），OK
        // B 按列读：相邻线程地址差 N×4 字节，不合并 ← 瓶颈
    }
    C[row * N + col] = sum;
}

// ---------------------------------------------------------------------------
// L1：合并访存版本
// 每线程一次算 4 个连续列，并用 float4 写回。
//
// 为什么这样就"合并"了：
//   线程 t 负责列 4t..4t+3，相邻线程负责的列也是连续的。
//   读 B 时，同一 warp 内 32 个线程读的地址连续覆盖 128 字节，
//   正好凑满一次内存事务——带宽利用率从 L0 的约 3% 提到接近 100%。
//   写 C 同理（float4 一次写 16 字节）。
// ---------------------------------------------------------------------------
__global__ void gemm_coalesced(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float* __restrict__ C,
                               int M, int N, int K) {
    int row = blockIdx.y;            // 每个 block 负责一行（行数由 grid.y 控制）
    int tid = threadIdx.x;           // 块内线程号
    // 必须叠加 blockIdx.x：否则每个 block 都重复算最左边 1024 列，其余列全零
    int col0 = (blockIdx.x * blockDim.x + tid) * 4;   // 本线程负责的起始列

    if (row >= M || col0 >= N) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    for (int k = 0; k < K; ++k) {
        float a = A[row * K + k];                    // 整块线程读同一个 a，广播
        int   b = k * N + col0;

        if (col0 + 3 < N) {
            // 4 个连续列 → 编译器向量化为一次 16 字节加载
            float4 bv = *reinterpret_cast<const float4*>(&B[b]);
            s0 += a * bv.x;
            s1 += a * bv.y;
            s2 += a * bv.z;
            s3 += a * bv.w;
        } else {                                      // 尾部边界逐个加，防越界
            if (col0 + 0 < N) s0 += a * B[b + 0];
            if (col0 + 1 < N) s1 += a * B[b + 1];
            if (col0 + 2 < N) s2 += a * B[b + 2];
            if (col0 + 3 < N) s3 += a * B[b + 3];
        }
    }

    if (col0 + 3 < N) {
        *reinterpret_cast<float4*>(&C[row * N + col0]) =
            make_float4(s0, s1, s2, s3);
    } else {
        if (col0 + 0 < N) C[row * N + col0 + 0] = s0;
        if (col0 + 1 < N) C[row * N + col0 + 1] = s1;
        if (col0 + 2 < N) C[row * N + col0 + 2] = s2;
        if (col0 + 3 < N) C[row * N + col0 + 3] = s3;
    }
}

// ---------------------------------------------------------------------------
// L2：共享内存分块（tiled）—— GEMM 优化的分水岭
//
// 核心思想：
//   不让每个线程自己去全局内存取数。块内 32×32 个线程协作，
//   一次把 A、B 各一个 32×32 子块搬进共享内存，然后所有人都从
//   共享内存读——每个全局元素被复用 32 次。
//
// 数字对比（K=4096）：
//   L0：每个输出元素读 K=4096 次全局 → 全局读总量 M×N×4096
//   L2：每 32×32 输出块只需读 32×4096 + 4096×32 次 → 摊薄后 2K/32 = 256 次
//   降为原来的 1/16。
//
// 两处 __syncthreads() 缺一不可：
//   第一处：等全块写完 shared，才能开始读（否则读到旧数据）
//   第二处：等全块读完，才能覆盖写入下一轮 tile（否则快线程冲掉慢线程的数据）
//   这就是简历里"搬入—同步—复用"的中间那步。
// ---------------------------------------------------------------------------
__global__ void gemm_tiled(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C,
                           int M, int N, int K) {
    __shared__ float As[TILE][TILE];   // A 的 tile：32 行 × 32 列(K)
    __shared__ float Bs[TILE][TILE];   // B 的 tile：32 行(K) × 32 列

    int tx = threadIdx.x;              // 块内列号 0..31
    int ty = threadIdx.y;              // 块内行号 0..31

    int row = blockIdx.y * TILE + ty;  // 本线程负责的全局行
    int col = blockIdx.x * TILE + tx;  // 本线程负责的全局列

    float sum = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE) {
        // ---- 搬入：每个线程往 shared 写一个元素 ----
        int a_col = k0 + tx;
        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;

        int b_row = k0 + ty;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();              // 路障①：搬完才能读

        // ---- 复用：从 shared 累加，32×32 个数据被整块复用 ----
        for (int k = 0; k < TILE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();              // 路障②：读完才能覆盖下一轮
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// ---------------------------------------------------------------------------
// L3：寄存器分块（register blocking）
// 在 L2 基础上让每个线程算 REG_N×REG_N（8×8）个输出，而不是 1 个。
//
// 配置：
//   blockDim = (4, 4) 线程，每线程 8×8 → 一个 block 算 32×32 输出
//   shared 仍是 32×32，由 16 个线程协作搬入（每线程搬 64 个元素）
//
// 为什么更快：
//   L2 每算一个输出，As[ty][k] 和 Bs[k][tx] 都要读一次 shared；
//   L3 每线程把 8 行 A、8 列 B 读进寄存器后，和另外 8 个值复用 8 次
//   乘加——shared 访问次数降为 1/8。
//
// 代价（权衡）：
//   8×8 累加器 = 64 个寄存器 + 8+8 暂存 ≈ 80+ 寄存器/线程。
//   T4 每 SM 65536 寄存器 → 约 800 线程/SM，占用率约 31%。
//   这是"用占用率换数据复用"的经典取舍——占用率低但 IPC 更高。
// ---------------------------------------------------------------------------
__global__ void gemm_regblock(const float* __restrict__ A,
                              const float* __restrict__ B,
                              float* __restrict__ C,
                              int M, int N, int K) {
    // +1 padding：消除 bank conflict（详见 L4 注释）
    // 32 个 bank 循环映射 32 字，若 As 的列索引是 32 的倍数，
    // 同一 warp 的线程会全撞在同一个 bank 上排队；+1 让相邻线程错开一格。
    __shared__ float As[TILE][TILE + 1];
    __shared__ float Bs[TILE][TILE + 1];

    const int tx = threadIdx.x;                       // 0..3
    const int ty = threadIdx.y;                       // 0..3

    // 本线程 8×8 输出子块的左上角（全局坐标）
    const int row0 = blockIdx.y * TILE + ty * REG_N;
    const int col0 = blockIdx.x * TILE + tx * REG_N;

    // 8×8 累加器，全在寄存器里
    float acc[REG_N][REG_N];
#pragma unroll
    for (int i = 0; i < REG_N; ++i)
#pragma unroll
        for (int j = 0; j < REG_N; ++j)
            acc[i][j] = 0.0f;

    float af[REG_N];    // 本线程 8 行 A 的暂存（寄存器）
    float bf[REG_N];    // 本线程 8 列 B 的暂存（寄存器）

    for (int k0 = 0; k0 < K; k0 += TILE) {
        // ---- 搬入：16 个线程协作搬 32×32 的 A 和 B ----
        // 32×32 = 1024 个元素 ÷ 16 线程 = 每线程 64 个
        for (int idx = ty * 4 + tx; idx < TILE * TILE; idx += 16) {
            int r = idx / TILE;                       // tile 内行 0..31
            int c = idx % TILE;                       // tile 内列 0..31

            // A tile：全局行 = block 的第 r 行，全局列 = k0 + c
            int aGRow = blockIdx.y * TILE + r;
            int aGCol = k0 + c;
            As[r][c] = (aGRow < M && aGCol < K) ? A[aGRow * K + aGCol] : 0.0f;

            // B tile：全局行 = k0 + r，全局列 = block 的第 c 列
            int bGRow = k0 + r;
            int bGCol = blockIdx.x * TILE + c;
            Bs[r][c] = (bGRow < K && bGCol < N) ? B[bGRow * N + bGCol] : 0.0f;
        }

        __syncthreads();            // 路障①

        // ---- 复用：每线程从 shared 读 8 行 A、8 列 B，算 8×8 ----
#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            // 预取：本线程 8 行 A 的第 k 个值、8 列 B 的第 k 个值
#pragma unroll
            for (int i = 0; i < REG_N; ++i)
                af[i] = As[ty * REG_N + i][k];
#pragma unroll
            for (int j = 0; j < REG_N; ++j)
                bf[j] = Bs[k][tx * REG_N + j];

            // 8×8 乘加，全在寄存器
#pragma unroll
            for (int i = 0; i < REG_N; ++i)
#pragma unroll
                for (int j = 0; j < REG_N; ++j)
                    acc[i][j] += af[i] * bf[j];
        }

        __syncthreads();            // 路障②
    }

    // 写回 8×8
#pragma unroll
    for (int i = 0; i < REG_N; ++i)
#pragma unroll
        for (int j = 0; j < REG_N; ++j)
            if (row0 + i < M && col0 + j < N)
                C[(row0 + i) * N + (col0 + j)] = acc[i][j];
}

// ---------------------------------------------------------------------------
// L4：float4 向量化加载
// 在 L3 基础上，把搬入 shared 的过程改成 float4 一次读 4 个连续 float。
//
// 为什么快：
//   一次 global memory 事务取 32/64/128 字节；
//   逐 float 读 = 每次 4 字节，事务利用率 4/32 = 12.5%；
//   float4 读 = 每次 16 字节，利用率 50%，配合对齐可到 100%。
//
// 对齐要求：reinterpret_cast 前地址必须 16 字节对齐。
//   A[aGRow * K + aGCol]：aGCol 是 4 的倍数（c4*4）时成立；
//   K 取 4096 这类 4 的倍数时天然满足。benchmark 里 K=N=4096。
//
// bank conflict（Nsight 里那个指标）：
//   shared memory 有 32 个 bank，每 bank 4 字节，循环映射到地址。
//   同一 warp 32 线程若访问同 bank 的不同地址，硬件要串行化执行
//   ——这就是 bank conflict。+1 padding 让第 t列映射到 bank (t+1)%32，
//   相邻线程错开一个 bank，冲突归零。
// ---------------------------------------------------------------------------
__global__ void gemm_float4(const float* __restrict__ A,
                            const float* __restrict__ B,
                            float* __restrict__ C,
                            int M, int N, int K) {
    __shared__ float As[TILE][TILE + 1];   // +1 padding 消 bank conflict
    __shared__ float Bs[TILE][TILE + 1];

    const int tx = threadIdx.x;                       // 0..3
    const int ty = threadIdx.y;                       // 0..3

    const int row0 = blockIdx.y * TILE + ty * REG_N;
    const int col0 = blockIdx.x * TILE + tx * REG_N;

    float acc[REG_N][REG_N];
#pragma unroll
    for (int i = 0; i < REG_N; ++i)
#pragma unroll
        for (int j = 0; j < REG_N; ++j)
            acc[i][j] = 0.0f;

    float af[REG_N];
    float bf[REG_N];

    for (int k0 = 0; k0 < K; k0 += TILE) {
        // ---- float4 搬入：每线程一次搬 4 个连续 float ----
        // A/B tile 各 32×32 = 1024 float = 256 个 float4
        // 16 线程 × 每线程 16 个 float4 = 256，正好
        for (int idx = ty * 4 + tx; idx < (TILE * TILE) / 4; idx += 16) {
            // --- A tile ---
            // A 是 row-major，同一行内列方向连续 → 沿列取 float4
            int r  = idx / (TILE / 4);        // tile 内行 0..31
            int c4 = idx % (TILE / 4);        // tile 内列组 0..7（每组 4 列）
            int aGRow = blockIdx.y * TILE + r;
            int aGCol = k0 + c4 * 4;

            if (aGRow < M && aGCol + 3 < K) {
                float4 v = *reinterpret_cast<const float4*>(&A[aGRow * K + aGCol]);
                As[r][c4 * 4 + 0] = v.x;
                As[r][c4 * 4 + 1] = v.y;
                As[r][c4 * 4 + 2] = v.z;
                As[r][c4 * 4 + 3] = v.w;
            } else {                          // 尾部逐个补 0，防越界
                As[r][c4 * 4 + 0] = (aGRow < M && aGCol + 0 < K) ? A[aGRow * K + aGCol + 0] : 0.0f;
                As[r][c4 * 4 + 1] = (aGRow < M && aGCol + 1 < K) ? A[aGRow * K + aGCol + 1] : 0.0f;
                As[r][c4 * 4 + 2] = (aGRow < M && aGCol + 2 < K) ? A[aGRow * K + aGCol + 2] : 0.0f;
                As[r][c4 * 4 + 3] = (aGRow < M && aGCol + 3 < K) ? A[aGRow * K + aGCol + 3] : 0.0f;
            }

            // --- B tile ---
            // B 是 row-major：同一行（K 方向固定）内沿 N 方向连续 → 沿列取 float4
            int brow  = idx / (TILE / 4);     // tile 内行（K 方向）0..31
            int bcol4 = idx % (TILE / 4);     // tile 内列组（N 方向）0..7
            int bGRow = k0 + brow;
            int bGCol = blockIdx.x * TILE + bcol4 * 4;

            if (bGRow < K && bGCol + 3 < N) {
                float4 v = *reinterpret_cast<const float4*>(&B[bGRow * N + bGCol]);
                Bs[brow][bcol4 * 4 + 0] = v.x;
                Bs[brow][bcol4 * 4 + 1] = v.y;
                Bs[brow][bcol4 * 4 + 2] = v.z;
                Bs[brow][bcol4 * 4 + 3] = v.w;
            } else {
                Bs[brow][bcol4 * 4 + 0] = (bGRow < K && bGCol + 0 < N) ? B[bGRow * N + bGCol + 0] : 0.0f;
                Bs[brow][bcol4 * 4 + 1] = (bGRow < K && bGCol + 1 < N) ? B[bGRow * N + bGCol + 1] : 0.0f;
                Bs[brow][bcol4 * 4 + 2] = (bGRow < K && bGCol + 2 < N) ? B[bGRow * N + bGCol + 2] : 0.0f;
                Bs[brow][bcol4 * 4 + 3] = (bGRow < K && bGCol + 3 < N) ? B[bGRow * N + bGCol + 3] : 0.0f;
            }
        }

        __syncthreads();            // 路障①

        // ---- 复用：与 L3 完全相同的 8×8 寄存器分块 ----
#pragma unroll
        for (int k = 0; k < TILE; ++k) {
#pragma unroll
            for (int i = 0; i < REG_N; ++i)
                af[i] = As[ty * REG_N + i][k];
#pragma unroll
            for (int j = 0; j < REG_N; ++j)
                bf[j] = Bs[k][tx * REG_N + j];

#pragma unroll
            for (int i = 0; i < REG_N; ++i)
#pragma unroll
                for (int j = 0; j < REG_N; ++j)
                    acc[i][j] += af[i] * bf[j];
        }

        __syncthreads();            // 路障②
    }

#pragma unroll
    for (int i = 0; i < REG_N; ++i)
#pragma unroll
        for (int j = 0; j < REG_N; ++j)
            if (row0 + i < M && col0 + j < N)
                C[(row0 + i) * N + (col0 + j)] = acc[i][j];
}
