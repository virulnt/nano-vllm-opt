import argparse
import types
from dataclasses import fields

import uvicorn

from myvllm.config import Config
from myvllm.engine.async_llm_engine import AsyncLLMEngine
from myvllm.server.api_server import create_app

# 运行时推导/覆盖的字段，不暴露为 CLI 参数。init=False 字段（如
# quant_artifact_metadata）不能传给 Config(**kwargs)，单独按 f.init 过滤，
# 不列在这里。
_SKIP_FIELDS = {"model", "hf_config", "eos", "num_kvcache_blocks"}


def _cli_arg_type(f):
    """从字段类型标注推导 argparse type，而不是从可能为 None 的默认值推导。

    `int | None` 字段（如 kv_eviction_min_retained_tokens）默认值是 None，
    `type(None)` 会误判成 str；改为拆 Union 取非 None 分支的真实类型。
    """
    tp = f.type
    if isinstance(tp, types.UnionType):
        non_none = [a for a in tp.__args__ if a is not type(None)]
        if len(non_none) == 1 and non_none[0] in (int, float, str):
            return non_none[0]
        return str
    if tp in (int, float, str):
        return tp
    return type(f.default) if f.default is not None else str


def main():
    """解析 Config 对应的 CLI 参数并启动 OpenAI-compatible API server。"""
    parser = argparse.ArgumentParser("python -m myvllm.server", description="myvllm OpenAI 兼容 API 服务")
    parser.add_argument("--model", required=True, help="本地模型目录")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default=None, help="/v1/models 展示与请求匹配用的模型名，默认取 --model")
    # 引擎参数从 Config 字段自动透传
    for f in fields(Config):
        if f.name in _SKIP_FIELDS or not f.init:
            continue
        name = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            parser.add_argument(name, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            parser.add_argument(name, type=_cli_arg_type(f), default=f.default)
    args = parser.parse_args()

    engine_kwargs = {
        f.name: getattr(args, f.name) for f in fields(Config) if f.name not in _SKIP_FIELDS and f.init
    }
    engine = AsyncLLMEngine(args.model, **engine_kwargs)
    app = create_app(engine, served_model=args.served_model_name or args.model)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
