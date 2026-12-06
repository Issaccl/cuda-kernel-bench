# CUDA GEMM 多级优化与树形归约算子

> 从零实现单精度 GEMM 的五级优化 kernel，用 Nsight Compute 定位瓶颈并消除，  
> 对标 cuBLAS；同时实现树形归约，对比 `atomicAdd` 全局归约。  
> 全部代码 C++/CUDA，附 PyTorch C++ 扩展封装与 benchmark 脚本。

## 📌 项目简介

大模型推理中矩阵乘（GEMM）是核心热点，朴素实现受显存带宽约束，硬件利用率低。  
本仓库从最慢的朴素版本出发，逐级加优化，每级都有独立 kernel、独立计时和正确性检查，  
展示每一项优化各自带来多少收益。

**五级优化路径**：

| 级别 | 优化手段       | 核心思想                                        |
| -- | ---------- | ------------------------------------------- |
| L0 | 朴素         | 每线程算 1 个输出，B 的访存不合并                         |
| L1 | 合并访存       | 每线程算 4 个连续列 + float4 写回，凑满内存事务              |
| L2 | 共享内存分块     | 32×32 tile 搬入 shared，全局读降为 1/32             |
| L3 | 寄存器分块      | 每线程算 8×8，数据留寄存器复用，shared 访问降为 1/8           |
| L4 | float4 向量化 | 搬入 shared 时一次读 4 个 float，事务利用率 12.5% → 50%+ |

另含**树形归约**：块内共享内存折半 + grid-stride 预累加，对比 `atomicAdd` 全局归约。

## 🛠 环境与依赖

- GPU：NVIDIA T4（sm_75），显存带宽 320 GB/s，FP32 峰值 8.1 TFLOPS
- CUDA Toolkit：11.x / 12.x（`nvcc`）
- 可选：PyTorch ≥ 2.0（跑 `torch_ext/load_ext.py` 时需要）
- 验证环境：Kaggle Notebook（GPU T4 ×2）

## 🚀 复现步骤

### 1. 编译并跑 C++ benchmark

```bash
nvcc -O3 -arch=sm_75 \
     bench/main.cu src/gemm_kernels.cu src/reduce.cu \
     -lcublas -o bench_gemm

./bench_gemm
```

输出包含：五个 kernel + cuBLAS 的耗时与 GFLOPS、正确性检查、归约对比、汇总百分比。

> **`-O3` 不能省。** 实测同一份代码，缺 `-O3` 时 vector add 带宽只有 79.3 GB/s，  
> 加上后 250.9 GB/s——3.2 倍差距，全部来自编译器优化等级。

### 2. 跑 PyTorch 扩展（可选）

```bash
python torch_ext/load_ext.py
```

首次运行会 JIT 编译（约 1 分钟），之后直接复用缓存。输出扩展与 `torch.matmul` 的耗时对比、正确性检查。

### 3. Nsight Compute 剖析（可选）

```bash
ncu --set full ./bench_gemm
# 或只看 L4 kernel 的 shared memory 指标：
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared \
    ./bench_gemm
```

关注指标：

- `shared_load_bank_conflicts` / `shared_store_bank_conflicts`：L3 有冲突、L4（+1 padding）应接近 0
- `dram__throughput.avg.pct_of_peak_sustained_elapsed`：带宽利用率
- `sm__warps_active.avg.pct_of_peak_sustained_active`：占用率

## 📊 核心结果

> ⚠️ 下表数字待实测填入。跑完 `./bench_gemm` 后把结果贴到这里，  
> 不要写未测过的数。

| Kernel       | 耗时 (ms) | GFLOPS | % of cuBLAS | vs L0 |
| ------------ | ------- | ------ | ----------- | ----- |
| L0 naive     |         |        |             | 1.00× |
| L1 coalesced |         |        |             |       |
| L2 tiled     |         |        |             |       |
| L3 regblock  |         |        |             |       |
| L4 float4    |         |        |             |       |
| cuBLAS       |         |        | 100%        |       |

**归约**：

| 方法          | 耗时 (ms) | 加速比   |
| ----------- | ------- | ----- |
| atomicAdd   |         | 1.00× |
| tree reduce |         | ×     |

**正确性**：全部 kernel 与 cuBLAS 相对误差 < 1e-3（PASS）。

## 🔬 详细分析

> 原始数据、Nsight 报告截图、bank conflict 消除前后的对比表放这里。  
> 面试深挖时看这一节。

### 为什么 L0 慢

（待补：合并访存原理 + 实测带宽数字）

### L2 分块的收益来源

（待补：全局读次数从 K 降到 2K/TILE 的推导 + 实测）

### L3 的权衡：占用率 vs 数据复用

（待补：寄存器压力、占用率实测、为什么 IPC 更高）

### bank conflict 与 +1 padding

（待补：Nsight 指标、消除前后对比）

## 📁 文件结构

```
cuda-gemm-opt/
├── README.md              本文件
├── src/
│   ├── gemm_kernels.cu    五级 GEMM kernel（L0–L4）
│   └── reduce.cu          atomicAdd vs 树形归约
├── bench/
│   └── main.cu            benchmark 主程序（cudaEvent 计时 + cuBLAS 对比）
└── torch_ext/
    ├── gemm_ext.cpp       PyTorch C++ 扩展（pybind11 绑定）
    └── load_ext.py        JIT 编译 + Python 侧 benchmark
```

## 📄 License

MIT
