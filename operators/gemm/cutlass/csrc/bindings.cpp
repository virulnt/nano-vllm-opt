// operators.gemm.cutlass 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_gemm_cutlass {

at::Tensor int8_gemm_cutlass(const at::Tensor& a, const at::Tensor& b,
                             const at::Tensor& a_scale, const at::Tensor& b_scale,
                             at::ScalarType out_dtype);

}  // namespace nano_gemm_cutlass

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.gemm CUTLASS backend (INT8 W8A8, EVT epilogue)";
    m.def("int8_gemm", &nano_gemm_cutlass::int8_gemm_cutlass, py::arg("a"), py::arg("b"),
          py::arg("a_scale"), py::arg("b_scale"), py::arg("out_dtype"));
}
