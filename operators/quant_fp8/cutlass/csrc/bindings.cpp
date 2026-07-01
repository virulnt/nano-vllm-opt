// operators.quant_fp8.cutlass 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_quant_fp8_cutlass {

at::Tensor fp8_gemm_cutlass(const at::Tensor& a, const at::Tensor& b,
                            const at::Tensor& a_scale, const at::Tensor& b_scale,
                            at::ScalarType out_dtype);

}  // namespace nano_quant_fp8_cutlass

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.quant_fp8 CUTLASS SM89 backend";
    m.def("fp8_gemm", &nano_quant_fp8_cutlass::fp8_gemm_cutlass, py::arg("a"), py::arg("b"),
          py::arg("a_scale"), py::arg("b_scale"), py::arg("out_dtype"));
}
