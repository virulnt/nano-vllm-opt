import types
import myvllm.engine.model_runner as mr


def test_init_distributed_uses_dist_url(monkeypatch):
    calls = {}
    monkeypatch.setattr(mr.dist, "init_process_group",
                        lambda *a, **k: calls.__setitem__("init", (a, k)))
    monkeypatch.setattr(mr.torch.cuda, "set_device",
                        lambda d: calls.__setitem__("dev", d))
    dummy = types.SimpleNamespace(dist_url="tcp://localhost:2334", world_size=1, rank=0)
    mr.ModelRunner._init_distributed(dummy)
    assert calls["init"][0][1] == "tcp://localhost:2334"   # init_url 位置参数
    assert calls["init"][1]["world_size"] == 1
    assert calls["init"][1]["rank"] == 0
    assert calls["dev"] == 0
