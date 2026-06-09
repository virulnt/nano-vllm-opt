import os
# 须在 import torch 前设置：部分环境 TorchInductor 编译触发 addr2line 挂死。
# torch 惰性缓存该配置，导入后再设无效，故置于文件最顶。
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import atexit
import gc

import pytest
import torch
import torch.distributed as dist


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


@pytest.fixture
def engine_factory():
    """构造引擎并保证测试失败时也会被释放，避免泄漏拖垮同进程的后续测试。"""
    engines = []

    def make(cls, *args, **kwargs):
        engine = cls(*args, **kwargs)
        engines.append(engine)
        return engine

    yield make
    for engine in engines:
        close_engine(engine)


@pytest.fixture(scope="module", autouse=True)
def _reap_leaked_process_group():
    # 兜底：直接构造 ModelRunner 的测试（或中途失败的测试）会留下默认进程组，
    # 让后续引擎初始化报 "trying to initialize the default process group twice!"。
    # module 级：允许模块内用 module fixture 共享进程组（如 test_quantized_linear），
    # 但不允许泄漏到下一个文件。直接构造 worker 的测试还会让 CUDA allocator
    # 保留已释放权重的缓存；下一模块按 mem_get_info 计算 KV 预算前必须一并回收。
    yield
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
