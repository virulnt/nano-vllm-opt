// operators.kv_cache.cuda 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_kv_cache {

void store_int8_cuda(const at::Tensor& key, const at::Tensor& value,
                     const at::Tensor& slot_mapping, at::Tensor& k_cache, at::Tensor& v_cache,
                     at::Tensor& k_qparams, at::Tensor& v_qparams,
                     const c10::optional<at::Tensor>& score_sum, double score_eps);

}  // namespace nano_kv_cache

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.kv_cache CUDA backend (INT8 store + score_sum)";
    m.def("store_int8", &nano_kv_cache::store_int8_cuda, py::arg("key"), py::arg("value"),
          py::arg("slot_mapping"), py::arg("k_cache"), py::arg("v_cache"), py::arg("k_qparams"),
          py::arg("v_qparams"), py::arg("score_sum") = py::none(), py::arg("score_eps"));
}
