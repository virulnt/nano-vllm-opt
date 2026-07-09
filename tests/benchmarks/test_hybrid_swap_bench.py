"""hybrid swap trace benchmark 的纯函数：trace 展开、判读与渲染。

真实四档运行需要 GPU 与 Qwen3.5 checkpoint，由 `python -m tests.benchmarks.hybrid_swap_bench`
单独执行；这里只锁定不依赖引擎的部分。
"""

import pytest

from tests.benchmarks.hybrid_swap_bench import (
    ARM_GROUPS,
    equality_matrix,
    expand_groups,
    format_bytes_table,
    format_equality_table,
    format_resume_table,
    make_prompts,
    output_fingerprint,
    prompt_fingerprint,
)


def _cell(arm, *, context=1024, tokens=(1, 2, 3), status="ok", weights="bf16", kv="fp16"):
    requests = [
        {"index": index, "output_token_ids": list(tokens), "output_sha256": output_fingerprint(list(tokens))}
        for index in range(2)
    ]
    return {
        "arm": arm,
        "weights": weights,
        "kvcache_dtype": kv,
        "context": context,
        "status": status,
        "requests": requests,
        "events": [
            {
                "kind": "prefill_mid",
                "resume_ready_s": 0.010,
                "checkpoint_bytes": {
                    "kv_payload": 8_388_608,
                    "kv_scale": 0,
                    "gdn_conv": 1_572_864,
                    "gdn_recurrent": 50_331_648,
                    "total": 60_293_120,
                },
            },
            {"kind": "decode_mid", "resume_ready_s": 0.020, "checkpoint_bytes": None},
        ],
    }


def test_cli_requires_explicit_host_budget_for_swap_arms(monkeypatch, capsys):
    from tests.benchmarks.hybrid_swap_bench import main

    monkeypatch.setattr("sys.argv", ["hybrid_swap_bench", "--arms", "C,D"])
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "--hybrid-swap-host-bytes" in capsys.readouterr().err


def test_make_prompts_is_deterministic_and_request_distinct():
    first = make_prompts(16)
    again = make_prompts(16)

    assert first == again
    assert [len(prompt) for prompt in first] == [16, 16]
    assert first[0] != first[1]
    assert prompt_fingerprint(first) == prompt_fingerprint(again)
    # 指纹对请求顺序敏感：换了顺序就是换了一条 trace。
    assert prompt_fingerprint(first) != prompt_fingerprint(list(reversed(first)))


def test_expand_groups_merges_arms_sharing_one_recovery_config():
    groups = expand_groups([1024, 4096], ["fp16"], ["bf16"], ["A", "B", "C", "D"])

    assert len(groups) == 4
    assert {group["preemption_recovery"] for group in groups} == set(ARM_GROUPS)
    by_key = {(group["context"], group["preemption_recovery"]): group["arms"] for group in groups}
    assert by_key[(1024, "recompute")] == ["A", "B"]
    assert by_key[(4096, "hybrid_swap")] == ["C", "D"]


def test_expand_groups_drops_recovery_configs_without_selected_arms():
    groups = expand_groups([1024], ["fp16", "fp8_per_token_head"], ["bf16"], ["D"])

    assert [group["preemption_recovery"] for group in groups] == ["hybrid_swap", "hybrid_swap"]
    assert [group["arms"] for group in groups] == [["D"], ["D"]]
    assert [group["kvcache_dtype"] for group in groups] == ["fp16", "fp8_per_token_head"]


def test_equality_matrix_reports_equal_mismatch_and_unavailable():
    cells = [
        _cell("A"),
        _cell("D"),
        _cell("B", tokens=(1, 2, 9)),
        _cell("C", status="arm_error:boom"),
        _cell("D", context=4096),
    ]

    rows = {(row["context"], row["arm"]): row for row in equality_matrix(cells)}

    assert rows[(1024, "D")]["verdict"] == "equal"
    assert rows[(1024, "D")]["mismatched_requests"] == []
    assert rows[(1024, "B")]["verdict"] == "mismatch"
    assert rows[(1024, "B")]["mismatched_requests"] == [0, 1]
    assert rows[(1024, "C")]["verdict"] == "unavailable"
    # 4096 只有候选档、没有 A 基线，不能当作一致。
    assert rows[(4096, "D")]["verdict"] == "unavailable"


def test_format_tables_render_measured_values_and_failure_reasons():
    cells = [_cell("A"), _cell("D"), _cell("B", status="engine_error:oom")]

    decode = format_resume_table(cells, [1024])
    prefill = format_resume_table(cells, [1024], "prefill_mid")
    bytes_table = format_bytes_table(cells)
    equality = format_equality_table(equality_matrix(cells))

    # 两个边界分表，不相加：decode_mid 20 ms、prefill_mid 10 ms。
    assert "| D async-swap | 20.0 |" in decode
    assert "| D async-swap | 10.0 |" in prefill
    assert "decode_mid 抢占恢复耗时" in decode
    assert "| B recompute | engine_error |" in decode
    assert "| C sync-swap | — |" in decode
    assert "50,331,648" in bytes_table
    assert "| bf16 | fp16 | 1024 | D async-swap | equal |" in equality
    assert "unavailable" in equality


def test_format_transfer_table_only_reports_the_blocking_sync_arm():
    from tests.benchmarks.hybrid_swap_bench import format_transfer_table

    sync = _cell("C")
    sync["events"][0]["blocking_wait_s"] = 0.0396
    sync["events"][1]["blocking_wait_s"] = 0.0295
    async_cell = _cell("D")

    table = format_transfer_table([sync, async_cell], [1024])

    assert "| prefill_mid | 39.6 |" in table
    assert "| decode_mid | 29.5 |" in table


def test_trace_events_stagger_the_two_preemption_boundaries():
    from tests.benchmarks.hybrid_swap_bench import trace_events

    events = trace_events(32)

    assert [event["kind"] for event in events] == ["prefill_mid", "decode_mid"]
    assert [event["target"] for event in events] == [1, 0]
    # decode 边界随输出长度走，且始终不早于第 4 个 token。
    assert events[1]["after_output_tokens"] == 16
    assert trace_events(4)[1]["after_output_tokens"] == 4


def test_format_wall_table_reports_all_four_arms():
    from tests.benchmarks.hybrid_swap_bench import format_wall_table

    cells = [dict(_cell(arm), wall_s=0.4 + index * 0.1) for index, arm in enumerate(("A", "B", "D"))]

    table = format_wall_table(cells, [1024])

    assert "| A no-preempt | 400.0 |" in table
    assert "| B recompute | 500.0 |" in table
    assert "| C sync-swap | — |" in table
    assert "| D async-swap | 600.0 |" in table
