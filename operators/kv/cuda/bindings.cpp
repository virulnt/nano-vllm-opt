// operators.kv.cuda 的 PyTorch extension 绑定。整个 extension 只能有一处 PYBIND11_MODULE；
// 各入口定义在对应 .cu 中，契约见其 Doxygen。

#include <torch/extension.h>

namespace nano_kv_cache {

// 定义在 store_fp16.cu：Scatter FP16/BF16 K/V 到同 dtype 分页 KV cache。
void store_fp16_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                     at::Tensor &k_cache, at::Tensor &v_cache);

// 定义在 store_quantized.cu：融合量化 K/V 到 scale-only FP8 E4M3FN 分页 KV cache。
void store_fp8_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping, at::Tensor &k_cache,
                    at::Tensor &v_cache, at::Tensor &k_scales, at::Tensor &v_scales,
                    const c10::optional<at::Tensor> &score_sum, double qmin, double qmax, double score_eps,
                    double scale_min, bool is_first_layer);

}  // namespace nano_kv_cache

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt native paged KV store backend";
    m.def("store_fp16", &nano_kv_cache::store_fp16_cuda, py::arg("key"), py::arg("value"), py::arg("slot_mapping"),
          py::arg("k_cache"), py::arg("v_cache"));
    m.def("store_fp8", &nano_kv_cache::store_fp8_cuda, py::arg("key"), py::arg("value"), py::arg("slot_mapping"),
          py::arg("k_cache"), py::arg("v_cache"), py::arg("k_scales"), py::arg("v_scales"),
          py::arg("score_sum") = py::none(), py::arg("qmin"), py::arg("qmax"), py::arg("score_eps"),
          py::arg("scale_min"), py::arg("is_first_layer") = true);
}
