"""Subprocess worker 的隔离环境契约。"""

from tests.benchmarks.subprocess_quant import WorkerRequest, _worker_env


def _request(operation: str) -> WorkerRequest:
    return WorkerRequest(operation, "/model", None, {})


def test_serving_worker_gets_a_private_loopback_rendezvous():
    env = _worker_env(_request("serving_cell"))
    assert env is not None
    scheme, address = env["NANO_VLLM_DIST_URL"].split("://")
    host, port = address.rsplit(":", 1)
    assert scheme == "tcp"
    assert host == "127.0.0.1"
    assert 0 < int(port) < 65536


def test_non_serving_worker_inherits_parent_environment_unchanged():
    assert _worker_env(_request("quality_eval")) is None
