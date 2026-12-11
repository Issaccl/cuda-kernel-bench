# -*- coding: utf-8 -*-
"""
load_ext.py —— 用 PyTorch JIT 编译 CUDA 扩展并跑 benchmark

做什么：
    1. torch.utils.cpp_extension.load 自动调 nvcc，编译 gemm_ext.cpp
       （连同 src/gemm_kernels.cu、src/reduce.cu 一起编）
    2. 在 Python 里调 gemm() 和 torch.matmul 对比
    3. 输出耗时对比，验证"封装为 PyTorch 扩展、可接入推理链路"这句

运行（Kaggle，已装 torch + CUDA）：
    python torch_ext/load_ext.py

依赖：
    torch（Kaggle 自带）、CUDA toolkit（nvcc，Kaggle 自带）
"""

import os
import time
import torch

# ---------------------------------------------------------------------------
# 路径：以仓库根目录为基准，保证在任何 cwd 下都能找到源文件
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ---------------------------------------------------------------------------
# JIT 编译：把 .cpp 和 .cu 一起交给 nvcc
# sources 里的路径必须是绝对路径或相对调用时的 cwd
# extra_cuda_cflags 里的 -O3 不能省——少了它带宽掉一半（实测 79→251 GB/s 那次的教训）
# ---------------------------------------------------------------------------
print("Compiling CUDA extension (first run takes ~1 min)...")
gemm_ext = torch.utils.cpp_extension.load(
    name="gemm_ext",
    sources=[
        os.path.join(HERE, "gemm_ext.cu"),
        os.path.join(ROOT, "src", "gemm_kernels.cu"),
        os.path.join(ROOT, "src", "reduce.cu"),
    ],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-arch=sm_75"],   # T4 = sm_75
    verbose=False,
)
print("Done.\n")


def bench(fn, warmup=3, reps=10):
    """通用计时：预热 warmup 次（丢弃），再跑 reps 次取平均，返回毫秒。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps   # 毫秒


def main():
    M = N = K = 4096
    print(f"GEMM {M}x{N}x{K} FP32")
    print("-" * 56)

    A = torch.randn(M, K, device="cuda", dtype=torch.float32)
    B = torch.randn(K, N, device="cuda", dtype=torch.float32)

    # 我们的扩展
    ms_ext = bench(lambda: gemm_ext.gemm(A, B))
    # PyTorch 内置（走 cuBLAS）
    ms_torch = bench(lambda: torch.matmul(A, B))

    flops = 2.0 * M * N * K
    gflops_ext = flops / (ms_ext * 1e-3) / 1e9
    gflops_torch = flops / (ms_torch * 1e-3) / 1e9

    print(f"  gemm_ext (ours) : {ms_ext:8.3f} ms   {gflops_ext:8.1f} GFLOPS")
    print(f"  torch.matmul   : {ms_torch:8.3f} ms   {gflops_torch:8.1f} GFLOPS")
    print(f"  ratio          : {ms_torch / ms_ext * 100:6.1f}% of torch")

    # 正确性：和 torch.matmul 结果比
    C_ours = gemm_ext.gemm(A, B)
    C_ref = torch.matmul(A, B)
    max_rel = ((C_ours - C_ref).abs() / (C_ref.abs() + 1e-6)).max().item()
    print(f"  max_rel_err    : {max_rel:.2e}  {'PASS' if max_rel < 1e-3 else 'FAIL'}")

    # ---- 归约 ----
    print("\nReduce n=16,000,000")
    print("-" * 56)
    n = 16_000_000
    x = torch.rand(n, device="cuda", dtype=torch.float32)

    ms_ours = bench(lambda: gemm_ext.reduce_sum(x), reps=20)
    ms_torch = bench(lambda: x.sum(), reps=20)

    print(f"  tree reduce     : {ms_ours:8.3f} ms")
    print(f"  torch.sum      : {ms_torch:8.3f} ms")
    print(f"  ratio          : {ms_torch / ms_ours * 100:6.1f}% of torch")

    s_ours = gemm_ext.reduce_sum(x).item()
    s_ref = x.sum().item()
    rel = abs(s_ours - s_ref) / (abs(s_ref) + 1e-6)
    print(f"  rel_err        : {rel:.2e}  {'PASS' if rel < 1e-4 else 'FAIL'}")


if __name__ == "__main__":
    main()
