// operators.gemm.cuda 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_gemm {

at::Tensor int8_gemm_cuda(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                          const at::Tensor& b_scale, at::ScalarType out_dtype, int64_t version);

int64_t default_version();

} // namespace nano_gemm

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.gemm CUDA backend (INT8 W8A8)";
    m.def("int8_gemm", &nano_gemm::int8_gemm_cuda, py::arg("a"), py::arg("b"), py::arg("a_scale"),
          py::arg("b_scale"), py::arg("out_dtype"), py::arg("version") = 0);
    m.def("default_version", &nano_gemm::default_version);
}
