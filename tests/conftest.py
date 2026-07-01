import os

# 须在 import torch 前设置：部分环境 TorchInductor 编译触发 addr2line 挂死。
# torch 惰性缓存该配置，导入后再设无效，故置于文件最顶。
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import gc

import pytest
import torch
import torch.distributed as dist

from helpers import close_engine


def pytest_collection_modifyitems(config, items):
    """让 `gpu` marker 自带执行力：无 CUDA 时统一跳过，而不是让用例报错。

    marker 只声明「这条用例要 GPU」，能不能跑由本钩子在收集期裁决。没有它，
    每个文件就得各写一份 `skipif(not torch.cuda.is_available())`，重复之外还会
    让 `-m "not gpu"` 失真——只有写了 marker 的那几个文件被过滤掉，其余在无卡
    机器上照样炸。新增需要 CUDA 的用例只加 marker，不要再写 skipif。

    模型、数据集或可选依赖的缺失不在此裁决：那是 `optional` marker 加各自
    skipif 的职责，因为条件因用例而异（模型路径、环境变量、第三方包）。
    """
    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(reason="需要 CUDA GPU（由 gpu marker 声明）")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)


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
