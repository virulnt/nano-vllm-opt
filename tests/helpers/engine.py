"""引擎生命周期 helper。将可复用普通函数置于 package 而非 `conftest`，避免 pytest 插件与普通导入形成两个模块对象并分叉状态。"""

import atexit
import gc

import torch


def close_engine(engine):
    """显式释放引擎（LLMEngine 或 AsyncLLMEngine）。幂等，可在测试中途提前调用。

    atexit 持有 engine.exit 的 bound method 引用，光 del 不释放权重；
    同进程串行建多个引擎必须显式退出，否则 KV cache 按剩余显存分配会失败。
    """
    if hasattr(engine, "shutdown"):  # AsyncLLMEngine，自身幂等
        engine.shutdown()
    elif hasattr(engine, "model_runner"):  # LLMEngine，exit 后属性被删，以此判幂等
        atexit.unregister(engine.exit)
        engine.exit()
    gc.collect()
    torch.cuda.empty_cache()
