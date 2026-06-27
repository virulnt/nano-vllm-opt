// operators.w4a16.cuda 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_w4a16 {

at::Tensor w4a16_gemm_cuda(const at::Tensor& x, const at::Tensor& qweight,
                          const at::Tensor& scales, int64_t group_size);

}  // namespace nano_w4a16

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.w4a16 CUDA backend";
    m.def("w4a16_gemm", &nano_w4a16::w4a16_gemm_cuda, py::arg("x"), py::arg("qweight"),
          py::arg("scales"), py::arg("group_size"));
}
