#pragma once

// KV store 的驱逐分数写入模式。它只描述 score page 的写入语义，不能与 activation 或 KV
// payload quant policy 混用；Mode::None 必须让 kernel 在编译期消除分数归约和 score page 访问。

namespace nano_kv_cache {

enum class ScoreMode {
    None,
    Overwrite,
    Accumulate,
};

}  // namespace nano_kv_cache
