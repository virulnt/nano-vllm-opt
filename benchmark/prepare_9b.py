"""准备 README 9B 输入数据与本机模型路径；不下载模型或保存测量结果。"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from benchmark.servegen_trace import SERVEGEN_COMMIT, directory_sha256
from benchmark.ppl_eval import (
    WIKITEXT2_RAW_TEST_SHA256,
    WIKITEXT2_SOURCE_URL,
    WIKITEXT2_SOURCE_ZIP_SHA256,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "benchmark/readme-9b.json"
SERVEGEN_URL = f"https://codeload.github.com/alibaba/ServeGen/zip/{SERVEGEN_COMMIT}"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def _ensure_file(path: Path, digest: str, fetch, *, offline: bool) -> None:
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"数据指纹不符，拒绝覆盖：{path}")
        return
    if offline:
        raise FileNotFoundError(path)
    content = fetch()
    if _sha256(content) != digest:
        raise ValueError(f"下载内容指纹不符：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
        temp = Path(tmp.name)
    temp.replace(path)


def _prepare_servegen(path: Path, digest: str, *, offline: bool) -> None:
    if path.exists():
        if directory_sha256(path) != digest:
            raise ValueError(f"ServeGen 数据指纹不符，拒绝覆盖：{path}")
        return
    if offline:
        raise FileNotFoundError(path)
    archive = zipfile.ZipFile(io.BytesIO(_download(SERVEGEN_URL)))
    prefix = f"ServeGen-{SERVEGEN_COMMIT}/data/reason/deepseek-r1/"
    members = [name for name in archive.namelist() if name.startswith(prefix) and name.endswith(("-trace.csv", "-dataset.json"))]
    if not members:
        raise ValueError("ServeGen archive 中缺少 deepseek-r1 数据")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        extracted = Path(staging) / "deepseek-r1"
        extracted.mkdir()
        for name in members:
            target = Path(name).name
            if name != prefix + target:
                raise ValueError(f"ServeGen archive 含非预期路径：{name}")
            (extracted / target).write_bytes(archive.read(name))
        if directory_sha256(extracted) != digest:
            raise ValueError("ServeGen 下载数据指纹与冻结配置不符")
        shutil.move(str(extracted), str(path))


def prepare(bf16_model: Path, fp8_model: Path, out: Path, *, offline: bool = False) -> None:
    """只在三个数据源指纹都吻合、两个本地模型目录存在时写出 9B 配置。"""
    for model in (bf16_model, fp8_model):
        if not model.is_dir():
            raise FileNotFoundError(f"请先准备模型目录：{model}")
    config = json.loads(SOURCE.read_text(encoding="utf-8"))
    workloads = config["matrix"]
    ppl = workloads["tableA_ppl"]["workload"]
    trace = workloads["table2"]["workload"]
    servegen = workloads["table3_pressure"]["workload"]
    corpus = ROOT / ppl["corpus"]

    def fetch_corpus() -> bytes:
        archive_bytes = _download(WIKITEXT2_SOURCE_URL)
        if _sha256(archive_bytes) != WIKITEXT2_SOURCE_ZIP_SHA256:
            raise ValueError("WikiText-2 原始 zip 指纹不符")
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            return archive.read("wikitext-2-raw/wiki.test.raw")

    _ensure_file(corpus, WIKITEXT2_RAW_TEST_SHA256, fetch_corpus, offline=offline)
    url = trace["trace_url"].replace("github.com/", "raw.githubusercontent.com/").replace("/blob/", "/")
    trace_path = ROOT / trace["trace_path"]
    _ensure_file(trace_path, trace["trace_sha256"], lambda: _download(url), offline=offline)
    _prepare_servegen(ROOT / servegen["servegen_dir"], servegen["servegen_sha256"], offline=offline)

    config["models"] = {"bf16_model": str(bf16_model.resolve()), "fp8_model": str(fp8_model.resolve())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"9B 输入指纹校验通过；配置已写入 {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16-model", type=Path, required=True)
    parser.add_argument("--fp8-model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "data/readme-9b-local.json")
    parser.add_argument("--offline", action="store_true", help="只校验已有数据，不下载")
    args = parser.parse_args()
    prepare(args.bf16_model, args.fp8_model, args.out, offline=args.offline)


if __name__ == "__main__":
    main()
