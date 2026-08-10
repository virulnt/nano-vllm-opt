---
type: 服务接口
title: OpenAI 风格 HTTP 服务与流式协议
description: 说明 myvllm.server 的启动入口、completion/chat 请求映射、SSE、参数边界和健康检查。
tags: [server, api, openai, streaming]
---

# OpenAI 风格 HTTP 服务与流式协议

`python -m myvllm.server` 的 `__main__.py` 创建 `AsyncLLMEngine`、调用 `create_app()` 并交给 Uvicorn；finally 必调用 `engine.shutdown()`。`api_server.py` 将 HTTP 层与异步引擎分开：前者只做协议、tokenization、预算和 SSE，后者管理 GPU 线程与取消，见[异步引擎](../engine/async.md)。

## 端点与请求语义

- `POST /v1/completions`：接受字符串 prompt 或一条 token-id 列表；非流式累积 `StreamDelta`，流式输出 `data: JSON\n\n` 和最后的 `data: [DONE]`。
- `POST /v1/chat/completions`：`encode_chat()` 调 tokenizer 的 `apply_chat_template`，兼容 Transformers 5 `BatchEncoding` 并规范为 `list[int]`；流式先发 assistant role，再发 content 和完成 chunk。

流式顺序不可交换：completion 先按 delta 发内容 JSON，chat 在内容前额外发 role 为 `assistant` 的首 chunk；生成结束后两者都发带 `finish_reason` 的空 delta。若请求 `stream_options.include_usage`，再发一个仅含 usage 的 chunk，最后才发 `data: [DONE]`。非流式则将 token/text 累积进单个响应。
- `GET /v1/models`：仅返回配置的 served model；`GET /health` 在线程死亡时为 503，否则 200。

`build_sampling_params()` 将 `max_tokens` 截到 `max_model_len-prompt_len`。空 prompt、超上下文、`max_tokens<1`、负 temperature、`n!=1`、`best_of>1`、`echo=True` 都是 400。投机请求允许 `temperature=0`：`rejection_verify()` 的确定性分支保证贪心投机与非投机逐 token 一致；HTTP 层不得额外拒绝这一组合。

## 受限兼容而非 silent fallback

服务不支持多候选、echo、stop/logprobs 等完整 OpenAI 参数集。代码对一小组未实现但可忽略的字段发 warning 后忽略；这不是执行路径切换，也不表示语义兼容。无法验证的 Pydantic 请求统一转换为 OpenAI 风格 error JSON。不要因 endpoint 名称而声称具备完整 OpenAI API 行为。

```bash
uv run pytest tests/entrypoints/test_server_protocol.py -q
uv run --extra serve python -m myvllm.server --model /path/to/model --host 127.0.0.1 --port 8000
```