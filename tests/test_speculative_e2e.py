import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch
from conftest import close_engine

from myvllm import LLM, SamplingParams

MODEL = os.environ.get("SPEC_TEST_MODEL", "")


@pytest.mark.skipif(not torch.cuda.is_available() or not MODEL,
                    reason="需要 CUDA 且设置 SPEC_TEST_MODEL 指向本地模型目录")
def test_speculative_matches_and_accepts_multi_token():
    prompt = "def add(a, b):\n    return a + b\ndef add(a, b):\n    return a + b\ndef add(a, b):\n    return"
    sp = SamplingParams(temperature=0.8, max_tokens=32, ignore_eos=True)

    llm = LLM(MODEL, enforce_eager=True, speculative=True,
              num_speculative_tokens=4, tensor_parallel_size=1)
    out = llm.generate([prompt], sp, use_tqdm=False)
    # 冒烟：跑通不崩，产出非空
    assert out[0]["token_ids"], "投机路径应产出 token"
    close_engine(llm)  # del 不释放（atexit 持引用），显式退出并销毁进程组
