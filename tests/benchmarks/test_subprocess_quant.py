from tests.benchmarks.subprocess_quant import WorkerRequest


def test_worker_request_defaults_kvcache_fp16():
    """未显式给 kvcache_dtype 时默认 fp16，保持旧调用点兼容。"""
    req = WorkerRequest("lm_eval", "/m", None, {"tasks": []})
    assert req.kvcache_dtype == "fp16"


def test_worker_request_roundtrips_kvcache_dtype():
    """int8 开关经 to_json/from_json 往返不丢。"""
    req = WorkerRequest("lm_eval", "/m", "w8a8", {"tasks": []}, kvcache_dtype="int8")
    back = WorkerRequest.from_json(req.to_json())
    assert back.kvcache_dtype == "int8"
    assert back.quantization == "w8a8"
