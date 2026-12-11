// ============================================================================
// gemm_ext.cpp —— 把 CUDA kernel 封装成 PyTorch C++ 扩展
//
// 做什么：
//   暴露两个函数给 Python：
//     gemm(A, B)        → C = A @ B，内部走 L4 float4 kernel
//     reduce_sum(x)     → 标量求和，内部走两轮树形归约
//
// 为什么封装：
//   简历里写"算子封装为 PyTorch C++ 扩展，可接入推理链路"——
//   这就是那个扩展。Python 侧可以 torch.ops 或直接 import 调用，
//   和 torch.nn.Linear 之类的算子放在同一套生态里。
//
// 编译方式（免 setup.py，直接 JIT）：
//   Python 里 torch.utils.cpp_extension.load(...) 会自动调 nvcc。
//   详见同目录 load_ext.py。
// ============================================================================

#include <torch/extension.h>
#include <cuda_runtime.h>

// kernel 声明（实现在 ../src/gemm_kernels.cu、../src/reduce.cu）
// 用 .cu 扩展名是为了让 PyTorch JIT 调用 nvcc 编译本文件：
// __global__ 是 CUDA 关键字，g++ 编译的 .cpp 不认识它
__global__ void gemm_float4(const float*, const float*, float*, int, int, int);
__global__ void reduce_tree(const float*, float*, int);

// ---------------------------------------------------------------------------
// CUDA 错误检查：把 cudaError_t 转成带文件行号的异常，Python 侧能 catch
// ---------------------------------------------------------------------------
#define CUDA_CHECK_THROW(call)                                             \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            throw std::runtime_error(                                      \
                std::string("CUDA error: ") + cudaGetErrorString(err));    \
        }                                                                  \
    } while (0)

// ---------------------------------------------------------------------------
// gemm(A, B) -> C
// 输入：A (M×K)、B (K×N)，必须是 float32、contiguous、在 CUDA 设备上
// 输出：C (M×N)
// ---------------------------------------------------------------------------
torch::Tensor gemm(torch::Tensor A, torch::Tensor B) {
    // ---- 输入校验：类型、设备、维度、连续性 ----
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
    TORCH_CHECK(A.dtype() == torch::kFloat32 && B.dtype() == torch::kFloat32,
                "A and B must be float32");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A and B must be 2-D");
    TORCH_CHECK(A.size(1) == B.size(0), "inner dims must match: A is MxK, B is KxN");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(),
                "A and B must be contiguous (use .contiguous())");

    const int M = A.size(0);
    const int K = A.size(1);
    const int N = B.size(1);

    // 分配输出
    torch::Tensor C = torch::empty({M, N}, A.options());

    // ---- 启动配置：与 bench 里 L4 一致 ----
    // block 4×4 线程，每线程 8×8 → block 覆盖 32×32
    dim3 block(4, 4);
    dim3 grid((N + 31) / 32, (M + 31) / 32);

    gemm_float4<<<grid, block>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, N, K);

    CUDA_CHECK_THROW(cudaGetLastError());          // 捕获 launch 配置错误
    CUDA_CHECK_THROW(cudaDeviceSynchronize());     // 捕获 kernel 执行错误

    return C;
}

// ---------------------------------------------------------------------------
// reduce_sum(x) -> 标量
// 输入：x (n,) float32 CUDA tensor
// 输出：0 维 tensor（标量）
// ---------------------------------------------------------------------------
torch::Tensor reduce_sum(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(x.dim() == 1, "x must be 1-D");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    const int n = x.size(0);
    const int blocks1 = 256;                   // 第一轮块数

    // 第一轮：256 个部分和
    torch::Tensor part = torch::empty({blocks1}, x.options());
    reduce_tree<<<blocks1, 256>>>(
        x.data_ptr<float>(), part.data_ptr<float>(), n);
    CUDA_CHECK_THROW(cudaGetLastError());

    // 第二轮：256 → 1
    torch::Tensor out = torch::empty({}, x.options());   // 0 维
    reduce_tree<<<1, 256>>>(
        part.data_ptr<float>(), out.data_ptr<float>(), blocks1);
    CUDA_CHECK_THROW(cudaGetLastError());
    CUDA_CHECK_THROW(cudaDeviceSynchronize());

    return out;
}

// ---- Python 绑定 ----
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm", &gemm, "GEMM C = A @ B (float4 optimized kernel)",
          py::arg("A"), py::arg("B"));
    m.def("reduce_sum", &reduce_sum, "Sum of a 1-D float32 tensor (tree reduce)",
          py::arg("x"));
}
