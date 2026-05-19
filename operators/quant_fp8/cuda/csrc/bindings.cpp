// operators.quant_fp8.cuda 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_quant_fp8 {

at::Tensor fp8_gemm_cuda(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                         const at::Tensor& b_scale, at::ScalarType out_dtype);

} // namespace nano_quant_fp8

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.quant_fp8 CUDA backend";
    m.def("fp8_gemm", &nano_quant_fp8::fp8_gemm_cuda, py::arg("a"), py::arg("b"),
          py::arg("a_scale"), py::arg("b_scale"), py::arg("out_dtype"));
}
