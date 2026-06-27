// operators.fused_quant.cuda 的 PyTorch extension 绑定。
//
// 三个 kernel 都返回 vector<at::Tensor>，Python wrapper 再拆成元组——pybind 对
// std::vector<at::Tensor> 的转换是现成的，比在 C++ 侧拼 tuple 少一层模板。

#include <torch/extension.h>
#include <vector>

namespace nano_fused_quant {

std::vector<at::Tensor> rmsnorm_quantized_cuda(const at::Tensor& x, const at::Tensor& weight, double eps,
                                               const std::optional<at::Tensor>& residual);

std::vector<at::Tensor> silu_and_mul_quantized_cuda(const at::Tensor& x);

} // namespace nano_fused_quant

namespace nano_quant {

std::vector<at::Tensor> quant_per_token_cuda(const at::Tensor& x);

} // namespace nano_quant

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.fused_quant CUDA backend";
    m.def("quant_per_token", &nano_quant::quant_per_token_cuda, py::arg("x"));
    m.def("rmsnorm_quantized", &nano_fused_quant::rmsnorm_quantized_cuda, py::arg("x"), py::arg("weight"),
          py::arg("eps"), py::arg("residual") = std::nullopt);
    m.def("silu_and_mul_quantized", &nano_fused_quant::silu_and_mul_quantized_cuda, py::arg("x"));
}
