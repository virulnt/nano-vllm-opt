import argparse
from dataclasses import fields

import uvicorn

from myvllm.config import Config
from myvllm.engine.async_llm_engine import AsyncLLMEngine
from myvllm.server.api_server import create_app

# 内部推导/运行时覆盖的字段，不暴露为 CLI 参数
_SKIP_FIELDS = {"model", "hf_config", "eos", "num_kvcache_blocks"}


def main():
    """解析 Config 对应的 CLI 参数并启动 OpenAI-compatible API server。"""
    parser = argparse.ArgumentParser("python -m myvllm.server", description="myvllm OpenAI 兼容 API 服务")
    parser.add_argument("--model", required=True, help="本地模型目录")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default=None, help="/v1/models 展示与请求匹配用的模型名，默认取 --model")
    # 引擎参数从 Config 字段自动透传
    for f in fields(Config):
        if f.name in _SKIP_FIELDS:
            continue
        name = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            parser.add_argument(name, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            arg_type = type(f.default) if f.default is not None else str
            parser.add_argument(name, type=arg_type, default=f.default)
    args = parser.parse_args()

    engine_kwargs = {f.name: getattr(args, f.name) for f in fields(Config) if f.name not in _SKIP_FIELDS}
    engine = AsyncLLMEngine(args.model, **engine_kwargs)
    app = create_app(engine, served_model=args.served_model_name or args.model)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
