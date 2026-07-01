"""引擎生命周期 helper。

放在 `helpers` 包而不是根 `conftest.py`：`from conftest import close_engine` 会让
pytest 已经作为插件加载过的 conftest 再被当成普通模块导入一次，同一份代码存在两个
模块对象，模块级状态（atexit 注册、fixture 缓存）随之分叉。测试要复用的普通函数走
可导入的包，fixture 才留在 conftest。
"""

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
