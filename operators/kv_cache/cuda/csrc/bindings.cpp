// operators.kv_cache.cuda 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_kv_cache {

/// \brief 融合量化 K/V 到 scale-only 对称 INT8 分页 KV cache。
/// \param key/value (tokens, kv_heads, head_dim) fp16/bf16。
/// \param slot_mapping (tokens) int32, -1 表示不写入。
/// \param k_cache/v_cache (num_blocks, block_size, kv_heads, head_dim) signed int8。
/// \param k_scales/v_scales payload.shape[:-1] float32。
/// \param score_sum 可选 (num_blocks) float32 驱逐分数旁挂表。
/// \param qmin 逻辑量化区间下界，由 Python 侧 myvllm.engine.kv_quant.quant_bounds()
///     传入，本文件不重复硬编码。
/// \param qmax 逻辑量化区间上界，同上。
/// \param score_eps 驱逐分母下限。
/// \param scale_min 对称量化 scale 下限。
void store_int8_cuda(
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& slot_mapping,
    at::Tensor& k_cache,
    at::Tensor& v_cache,
    at::Tensor& k_scales,
    at::Tensor& v_scales,
    const c10::optional<at::Tensor>& score_sum,
    double qmin,
    double qmax,
    double score_eps,
    double scale_min);

}  // namespace nano_kv_cache

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.kv_cache CUDA backend (symmetric INT8 store + score_sum)";
    m.def(
        "store_int8", &nano_kv_cache::store_int8_cuda, py::arg("key"), py::arg("value"),
        py::arg("slot_mapping"), py::arg("k_cache"), py::arg("v_cache"), py::arg("k_scales"),
        py::arg("v_scales"), py::arg("score_sum") = py::none(), py::arg("qmin"), py::arg("qmax"),
        py::arg("score_eps"), py::arg("scale_min"));
}
