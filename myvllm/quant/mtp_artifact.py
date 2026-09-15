"""从 Qwen3.5 base checkpoint 只抽取 ``mtp.*`` 张量，生成独立的 BF16 MTP 产物。

自量化的 compressed-tensors 产物不含 MTP 层（recipe ignore ``mtp.*``，transformers 的
Qwen3.5 类加载时也丢弃它），而完整 base 有几十 GB。这里按 safetensors 表头记录的字节区间
发 HTTP Range 请求，只下载 ``mtp.*``（27B 约 1.7 GB），原样写回一个 ``mtp.safetensors``，
不做任何数值转换；产物附 ``artifact_manifest.json``，记录来源仓库与 revision。

``HF_ENDPOINT`` 与 ``HF_TOKEN`` 按 huggingface_hub 的约定读取，镜像站（如 AutoDL 常用的
hf-mirror）也可用。
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import save_file

from myvllm.quant.artifact import (
    ARTIFACT_MANIFEST_FILENAME,
    ArtifactManifest,
    QuantArtifactError,
    build_artifact_files,
    dump_canonical_json,
)

MTP_PREFIX = "mtp."
MTP_WEIGHTS_FILENAME = "mtp.safetensors"
MTP_KERNEL_VERSION = "nano-vllm-opt-mtp-bf16-v1"

# safetensors dtype 记号 → torch dtype；MTP 层在已知 base 里全是 BF16，其余记号显式拒绝。
_SAFETENSORS_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

# fetch(filename, byte_range) -> bytes；byte_range 为闭区间 (start, end)，None 表示整个文件。
Fetcher = Callable[[str, "tuple[int, int] | None"], bytes]


def hf_fetcher(repo_id: str, revision: str, *, endpoint: str | None = None, token: str | None = None) -> Fetcher:
    """返回按 ``{endpoint}/{repo}/resolve/{revision}/{filename}`` 取字节的 fetcher。"""
    base = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    token = token if token is not None else os.environ.get("HF_TOKEN")

    def fetch(filename: str, byte_range: tuple[int, int] | None) -> bytes:
        request = urllib.request.Request(f"{base}/{repo_id}/resolve/{revision}/{filename}")
        if byte_range is not None:
            request.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(request, timeout=300) as response:
            payload = response.read()
            # 服务器忽略 Range 时会回 200 与整个文件；此时长度对不上，按错误处理而不是悄悄吞下整片分片。
            if byte_range is not None and response.status != 206:
                raise QuantArtifactError(f"{filename} 的 Range 请求未被服务器支持（HTTP {response.status}）")
        return payload

    return fetch


def _read_header(fetch: Fetcher, filename: str) -> tuple[int, dict]:
    """返回 (数据区起始偏移, 表头 JSON)。"""
    raw_len = fetch(filename, (0, 7))
    if len(raw_len) != 8:
        raise QuantArtifactError(f"{filename} 表头长度字段应为 8 字节，实际 {len(raw_len)}")
    header_len = struct.unpack("<Q", raw_len)[0]
    header = json.loads(fetch(filename, (8, 7 + header_len)))
    header.pop("__metadata__", None)
    return 8 + header_len, header


def extract_mtp_weights(fetch: Fetcher, out_dir: str | Path, *, source_model: str, source_revision: str) -> Path:
    """抽取 ``mtp.*`` 写入 ``out_dir``，返回产物目录。

    Raises:
        QuantArtifactError: base 没有 MTP 张量、dtype 不受支持、下载长度与表头不符。
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(fetch("config.json", None))
    index = json.loads(fetch("model.safetensors.index.json", None))
    weight_map: dict[str, str] = index["weight_map"]
    shards = sorted({shard for name, shard in weight_map.items() if name.startswith(MTP_PREFIX)})
    if not shards:
        raise QuantArtifactError(f"{source_model} 没有 {MTP_PREFIX}* 张量，无法抽取 MTP 层")

    tensors: dict[str, torch.Tensor] = {}
    for shard in shards:
        data_start, header = _read_header(fetch, shard)
        for name, meta in header.items():
            if not name.startswith(MTP_PREFIX):
                continue
            dtype = _SAFETENSORS_DTYPES.get(meta["dtype"])
            if dtype is None:
                raise QuantArtifactError(f"{name} 的 dtype {meta['dtype']} 不受支持")
            begin, end = meta["data_offsets"]
            payload = fetch(shard, (data_start + begin, data_start + end - 1))
            if len(payload) != end - begin:
                raise QuantArtifactError(f"{name} 下载 {len(payload)} 字节，表头记录 {end - begin} 字节")
            tensors[name] = torch.frombuffer(bytearray(payload), dtype=dtype).reshape(meta["shape"])

    expected = {name for name in weight_map if name.startswith(MTP_PREFIX)}
    if set(tensors) != expected:
        raise QuantArtifactError(f"抽到的 MTP 张量与 index 不一致：缺 {sorted(expected - set(tensors))[:4]}")

    save_file(tensors, out / MTP_WEIGHTS_FILENAME, metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = ArtifactManifest(
        model_version=f"{source_model}@{source_revision}",
        quant_version="bf16-unquantized",
        kernel_version=MTP_KERNEL_VERSION,
        source_model=source_model,
        source_revision=source_revision,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        files=build_artifact_files(out, ("config.json", MTP_WEIGHTS_FILENAME)),
    )
    dump_canonical_json(manifest.to_json(), out / ARTIFACT_MANIFEST_FILENAME)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="从 Qwen3.5 base 只下载并抽取 mtp.* 张量")
    parser.add_argument("--repo", default="Qwen/Qwen3.5-27B")
    parser.add_argument("--revision", required=True, help="固定到 commit sha，manifest 记录的就是它")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = extract_mtp_weights(
        hf_fetcher(args.repo, args.revision), args.out, source_model=args.repo, source_revision=args.revision
    )
    print(out)


if __name__ == "__main__":
    main()
