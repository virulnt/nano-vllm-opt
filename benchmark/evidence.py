"""Table 2 原始 worker 结果（records/timeline）的 lossless JSON split。

serving worker 一次会话的 records/timeline 可以很大；这里把它拆成有界大小的 part
文件并在拆分后立即重建校验，换取「不再手写一个超大 result.json」，而不是为了满足
某种证据封存协议——那套 batch 级证据索引/交付体量校验曾服务于已下线的
`confirmation --strict` 发布流程，随它一起移除。
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

SPLIT_SCHEMA = "readme-fp8-lossless-json-split/1"
PART_BYTES = 900_000


class EvidenceError(RuntimeError):
    """原始证据不能无损重建，或文件内容与批次索引不一致。"""


def _encoded(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _canonical_sha(value: object) -> str:
    return _sha_bytes(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode())


def _write_json(path: Path, value: object) -> tuple[int, str]:
    data = _encoded(value)
    path.write_bytes(data)
    return len(data), _sha_bytes(data)


def _split_list(path: Path, stem: str, field: str, items: list[Any],
                max_part_bytes: int) -> list[dict[str, Any]]:
    chunks = []
    start = 0
    part = 0
    while start < len(items):
        end = start + 1
        while end <= len(items):
            payload = {"field": field, "start": start, "items": items[start:end]}
            if len(_encoded(payload)) > max_part_bytes:
                end -= 1
                break
            end += 1
        if end > len(items):
            end = len(items)
        if end == start:
            raise EvidenceError(f"{path}: {field}[{start}] 单项超过 part 上限 {max_part_bytes}")
        payload = {"field": field, "start": start, "items": items[start:end]}
        name = f"{stem}.{field}.part-{part:03d}.json"
        size, digest = _write_json(path.parent / name, payload)
        chunks.append({"path": name, "sha256": digest, "size_bytes": size,
                       "start": start, "end": end, "count": end - start})
        start = end
        part += 1
    return chunks


def split_worker_result(result_path: Path | str, *, max_part_bytes: int = PART_BYTES) -> Path:
    """把 serving worker 的 records/timeline 拆成可独立校验的 JSON part。

    原文件的 byte SHA 与规范化对象 SHA 都保留在 manifest；删除原文件前先完整重建并逐对象比较。
    """
    path = Path(result_path)
    raw = path.read_bytes()
    document = json.loads(raw)
    cell = document.get("cell")
    if not isinstance(cell, dict):
        raise EvidenceError(f"worker result 不是 {{cell: object}}：{path}")
    metadata = copy.deepcopy(document)
    split_fields: dict[str, list[Any]] = {}
    for field in ("records", "timeline"):
        items = metadata["cell"].pop(field, None)
        if not isinstance(items, list):
            raise EvidenceError(f"{path}: cell.{field} 不是数组")
        split_fields[field] = items

    stem = path.stem
    metadata_name = f"{stem}.metadata.json"
    metadata_size, metadata_digest = _write_json(path.parent / metadata_name, metadata)
    fields = {}
    for field, items in split_fields.items():
        fields[field] = {
            "count": len(items),
            "chunks": _split_list(path, stem, field, items, max_part_bytes),
        }
    manifest = {
        "schema": SPLIT_SCHEMA,
        "source_path": path.name,
        "source_size_bytes": len(raw),
        "source_sha256": _sha_bytes(raw),
        "canonical_document_sha256": _canonical_sha(document),
        "metadata": {"path": metadata_name, "sha256": metadata_digest,
                     "size_bytes": metadata_size},
        "fields": fields,
        "reconstruction": (
            "Load metadata, then concatenate each field's chunks in start order into cell.<field>."
        ),
    }
    manifest_path = path.with_name(f"{stem}.split-manifest.json")
    _write_json(manifest_path, manifest)
    if reconstruct_split(manifest_path) != document:
        raise EvidenceError(f"lossless reconstruction failed：{path}")
    path.unlink()
    return manifest_path


def reconstruct_split(manifest_path: Path | str) -> dict:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SPLIT_SCHEMA:
        raise EvidenceError(f"未知 split schema：{manifest.get('schema')!r}")
    metadata_path = manifest_path.parent / manifest["metadata"]["path"]
    if metadata_path.stat().st_size != manifest["metadata"]["size_bytes"] \
            or _sha_file(metadata_path) != manifest["metadata"]["sha256"]:
        raise EvidenceError(f"split metadata 大小/hash 不符：{metadata_path}")
    document = json.loads(metadata_path.read_text(encoding="utf-8"))
    for field, field_info in manifest["fields"].items():
        values = []
        for chunk in field_info["chunks"]:
            path = manifest_path.parent / chunk["path"]
            if path.stat().st_size != chunk["size_bytes"] or _sha_file(path) != chunk["sha256"]:
                raise EvidenceError(f"split part 大小/hash 不符：{path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("field") != field or payload.get("start") != len(values):
                raise EvidenceError(f"split part 顺序不连续：{path}")
            values.extend(payload["items"])
        if len(values) != field_info["count"]:
            raise EvidenceError(f"split field 数量不符：{manifest_path} cell.{field}")
        document["cell"][field] = values
    if _canonical_sha(document) != manifest["canonical_document_sha256"]:
        raise EvidenceError(f"split canonical hash 不符：{manifest_path}")
    return document
