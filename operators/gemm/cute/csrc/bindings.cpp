// operators.gemm.cute 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_gemm_cute {

at::Tensor int8_gemm_cute(const at::Tensor& a, const at::Tensor& b,
                          const at::Tensor& a_scale, const at::Tensor& b_scale,
                          at::ScalarType out_dtype);

}  // namespace nano_gemm_cute

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.gemm C++ CuTe IMMA backend";
    m.def("int8_gemm", &nano_gemm_cute::int8_gemm_cute, py::arg("a"), py::arg("b"),
          py::arg("a_scale"), py::arg("b_scale"), py::arg("out_dtype"));
}
