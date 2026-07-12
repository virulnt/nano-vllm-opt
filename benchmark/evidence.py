"""README FP8 批次原始证据的 lossless JSON split 与内容索引。"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

SPLIT_SCHEMA = "readme-fp8-lossless-json-split/1"
INDEX_SCHEMA = "readme-fp8-evidence-index/1"
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_BATCH_BYTES = 25 * 1024 * 1024
PART_BYTES = 900_000
INDEX_NAME = "evidence-index.json"
_DERIVED = frozenset({INDEX_NAME, "summary.json", "summary.manifest.json", "readme-tables.md"})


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


def _indexed_files(batch: Path) -> list[Path]:
    return sorted(
        path for path in batch.rglob("*")
        if path.is_file() and path.relative_to(batch).as_posix() not in _DERIVED
    )


def validate_delivery_size(batch_dir: Path | str) -> tuple[int, int]:
    """检查最终交付目录（包括 index 与派生表），而不只检查被索引的 raw。"""
    batch = Path(batch_dir)
    files = [path for path in batch.rglob("*") if path.is_file()]
    oversized = [path for path in files if path.stat().st_size > MAX_FILE_BYTES]
    if oversized:
        raise EvidenceError(f"最终交付仍有超过 2 MiB 的文件：{oversized}")
    total = sum(path.stat().st_size for path in files)
    if total > MAX_BATCH_BYTES:
        raise EvidenceError(f"最终交付 {total} bytes 超过 25 MiB")
    return len(files), total


def build_evidence_index(batch_dir: Path | str) -> Path:
    batch = Path(batch_dir)
    files = _indexed_files(batch)
    oversized = [path for path in files if path.stat().st_size > MAX_FILE_BYTES]
    if oversized:
        raise EvidenceError(f"批次仍有超过 2 MiB 的文件：{oversized}")
    total = sum(path.stat().st_size for path in files)
    if total > MAX_BATCH_BYTES:
        raise EvidenceError(f"批次原始证据 {total} bytes 超过 25 MiB")
    splits = sorted(batch.rglob("result.split-manifest.json"))
    split_entries = []
    for path in splits:
        reconstruct_split(path)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        split_entries.append({
            "path": path.relative_to(batch).as_posix(),
            "source_path": manifest["source_path"],
            "source_size_bytes": manifest["source_size_bytes"],
            "source_sha256": manifest["source_sha256"],
            "canonical_document_sha256": manifest["canonical_document_sha256"],
        })
    payload = {
        "schema": INDEX_SCHEMA,
        "batch_id": json.loads((batch / "frozen.json").read_text()).get("batch_id"),
        "excluded_derived_files": sorted(_DERIVED - {INDEX_NAME}),
        "file_count": len(files),
        "file_bytes": total,
        "lossless_worker_splits": split_entries,
        "files": [{"path": path.relative_to(batch).as_posix(),
                   "size_bytes": path.stat().st_size, "sha256": _sha_file(path)}
                  for path in files],
    }
    index = batch / INDEX_NAME
    index.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    validate_delivery_size(batch)
    return index


def ensure_evidence_index(batch_dir: Path | str) -> Path:
    """首次 render 封存索引；后续 render 只验证，绝不用当前内容覆盖历史 seal。"""
    batch = Path(batch_dir)
    index = batch / INDEX_NAME
    if index.is_file():
        validate_evidence_index(batch)
        return index
    return build_evidence_index(batch)


def validate_evidence_index(batch_dir: Path | str) -> dict:
    batch = Path(batch_dir)
    index_path = batch / INDEX_NAME
    if not index_path.is_file():
        raise EvidenceError(f"证据索引缺失：{index_path}")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if payload.get("schema") != INDEX_SCHEMA:
        raise EvidenceError(f"未知证据索引 schema：{payload.get('schema')!r}")
    expected = {entry["path"]: entry for entry in payload.get("files", ())}
    actual = {path.relative_to(batch).as_posix(): path for path in _indexed_files(batch)}
    if set(expected) != set(actual):
        raise EvidenceError(
            f"证据索引与目录不一致：未登记={sorted(set(actual)-set(expected))}，"
            f"无文件={sorted(set(expected)-set(actual))}"
        )
    for name, entry in expected.items():
        path = actual[name]
        if path.stat().st_size != entry["size_bytes"] or _sha_file(path) != entry["sha256"]:
            raise EvidenceError(f"证据大小/hash 与索引不符：{path}")
    for split in payload.get("lossless_worker_splits", ()):
        reconstruct_split(batch / split["path"])
    if payload.get("file_count") != len(actual):
        raise EvidenceError("证据索引 file_count 不一致")
    if payload.get("file_bytes") != sum(path.stat().st_size for path in actual.values()):
        raise EvidenceError("证据索引 file_bytes 不一致")
    validate_delivery_size(batch)
    return payload
