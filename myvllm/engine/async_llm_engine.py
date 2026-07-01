import asyncio
import atexit
import queue
import threading
from dataclasses import dataclass

from myvllm.engine.llm_engine import LLMEngine
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams


@dataclass
class StreamDelta:
    """一次流式推送的增量；文本已避开未闭合的 UTF-8 token 边界。"""

    token_ids: list[int]  # 本次新增 token
    text_delta: str  # 本次新增文本（已处理 UTF-8 边界）
    finish_reason: str | None  # "stop" | "length" | None


class AsyncLLMEngine:
    """线程桥接的异步引擎：引擎状态只在引擎线程读写，asyncio 侧经命令队列提交 ADD/ABORT。

    - 引擎线程：空闲时阻塞等命令（schedule() 断言非空批，不能空转）；每步把增量
      经 call_soon_threadsafe 推进各请求的 asyncio.Queue。
    - 命令在两次 step() 之间生效，与调度中的批次无竞争。
    """

    def __init__(self, model: str, **kwargs):
        self._cmd: queue.Queue = queue.Queue()
        # seq_id -> (asyncio.Queue, 事件循环)。asyncio 侧注册，引擎线程读/清理
        self._streams: dict[int, tuple[asyncio.Queue, asyncio.AbstractEventLoop]] = {}
        self._dead: BaseException | None = None
        self._init_error: BaseException | None = None
        self._closed = False
        ready = threading.Event()
        self._thread = threading.Thread(
            target=self._engine_loop,
            args=(model, kwargs, ready),
            name="myvllm-engine",
            daemon=True,
        )
        self._thread.start()
        ready.wait()
        if self._init_error is not None:
            raise self._init_error
        atexit.register(self.shutdown)

    @property
    def tokenizer(self):
        """返回底层同步引擎的 tokenizer；仅在初始化成功后可用。"""
        return self.engine.tokenizer

    @property
    def max_model_len(self) -> int:
        """返回底层模型允许的最大上下文长度。"""
        return self.engine.config.max_model_len

    @property
    def speculative(self) -> bool:
        """返回当前引擎是否启用投机解码。"""
        return self.engine.scheduler.speculative

    @property
    def is_dead(self) -> bool:
        """返回引擎线程是否已因未处理异常终止。"""
        return self._dead is not None

    def shutdown(self):
        """停止引擎线程并唤醒在飞流；可重复调用。"""
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.shutdown)
        self._cmd.put(("stop", None))
        self._thread.join()
        # 在飞请求广播关停哨兵，避免 q.get() 永久挂起
        err = RuntimeError("engine is shut down")
        for _, (sq, loop) in list(self._streams.items()):
            try:
                loop.call_soon_threadsafe(sq.put_nowait, err)
            except RuntimeError:
                pass
        self._streams.clear()
        if hasattr(self, "engine"):
            atexit.unregister(self.engine.exit)
            self.engine.exit()

    async def generate(self, prompt: str | list[int], sampling_params: SamplingParams):
        """异步流式生成，并在协程取消或提前关闭时回收 KV block。

        Args:
            prompt: 原始文本或已编码 token id。
            sampling_params: 该请求的生成参数。

        Yields:
            每次解码产生的 ``StreamDelta``。

        Raises:
            RuntimeError: 引擎线程已终止或已关闭时。
            ValueError: prompt 为空时。
        """
        if self._dead is not None:
            raise RuntimeError("engine thread dead") from self._dead
        if self._closed:
            raise RuntimeError("engine is shut down")
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        else:
            # 强转 int：脏类型在此（请求侧）抛错，不允许穿进引擎线程打死主循环
            prompt = [int(t) for t in prompt]
        if not prompt:
            raise ValueError("prompt must not be empty")

        seq = Sequence(prompt, sampling_params)
        q: asyncio.Queue = asyncio.Queue()
        self._streams[seq.seq_id] = (q, asyncio.get_running_loop())
        self._cmd.put(("add", seq))
        # 复查：崩溃/关停若恰落在注册窗口内，广播照不到本流，这里兜底快速失败。
        # （置标志在前、广播在后，与此处注册在前、复查在后互补，任意交错必有一方覆盖）
        if self._dead is not None or self._closed:
            self._streams.pop(seq.seq_id, None)
            raise RuntimeError("engine thread dead or shut down")
        finished = False
        produced: list[int] = []
        emitted = 0  # 已发出的文本字符数
        try:
            while True:
                item = await q.get()
                if isinstance(item, BaseException):
                    raise RuntimeError("engine thread dead") from item
                delta, finish = item
                produced.extend(delta)
                full = self.tokenizer.decode(produced)
                # 末尾 U+FFFD 说明 token 边界切在多字节字符中间，扣住待补全；结束时全量放出
                safe = full if finish is not None else full.rstrip("�")
                text_delta = safe[emitted:]
                emitted = max(emitted, len(safe))
                yield StreamDelta(
                    token_ids=delta, text_delta=text_delta, finish_reason=finish
                )
                if finish is not None:
                    finished = True
                    return
        finally:
            if not finished:
                self._streams.pop(seq.seq_id, None)
                self._cmd.put(("abort", seq.seq_id))

    def _engine_loop(self, model: str, kwargs: dict, ready: threading.Event):
        try:
            self.engine = LLMEngine(model, **kwargs)
        except BaseException as e:
            self._init_error = e
            ready.set()
            return
        ready.set()
        try:
            while True:
                # 空闲时阻塞等首条命令，随后非阻塞 drain 积压
                cmds = []
                try:
                    cmds.append(self._cmd.get(block=self.engine.is_finished()))
                    while True:
                        cmds.append(self._cmd.get_nowait())
                except queue.Empty:
                    pass
                for op, payload in cmds:
                    if op == "stop":
                        return
                    if op == "add":
                        self.engine.scheduler.add(payload)
                    else:  # abort
                        self.engine.abort_request(payload)
                        self._streams.pop(payload, None)
                if self.engine.is_finished():
                    continue
                output, _, _ = self.engine.step()
                for seq_id, delta, finish in output:
                    stream = self._streams.get(seq_id)
                    if stream is None:
                        continue  # 已中止
                    if finish is not None:
                        self._streams.pop(seq_id, None)
                    sq, loop = stream
                    try:
                        loop.call_soon_threadsafe(sq.put_nowait, (delta, finish))
                    except RuntimeError:
                        # 事件循环已关闭：请求方消失，弃流并回收
                        self._streams.pop(seq_id, None)
                        self.engine.abort_request(seq_id)
        except BaseException as e:
            self._dead = e
            for _, (sq, loop) in list(self._streams.items()):
                try:
                    loop.call_soon_threadsafe(sq.put_nowait, e)
                except RuntimeError:
                    pass
            self._streams.clear()
            raise
