"""Qwen3.5 GDN state layout 与 sequence slot 管理。"""

from collections import deque
from collections.abc import Container
from dataclasses import dataclass

import torch

from operators.recurrent.gdn.checkpoint_contracts import QUANTIZED_CHECKPOINT_DTYPES, checkpoint_fields


def _gdn_dims(hf_config) -> tuple[int, int, int, int, int, int]:
    """返回 GDN state geometry。"""
    layer_types = getattr(hf_config, "layer_types", ())
    num_layers = sum(layer_type == "linear_attention" for layer_type in layer_types)
    if num_layers == 0:
        return 0, 0, 0, 0, 0, 0

    key_heads = hf_config.linear_num_key_heads
    value_heads = hf_config.linear_num_value_heads
    key_dim = hf_config.linear_key_head_dim
    value_dim = hf_config.linear_value_head_dim
    conv_dim = key_heads * key_dim * 2 + value_heads * value_dim
    return (
        num_layers,
        conv_dim,
        hf_config.linear_conv_kernel_dim,
        value_heads,
        key_dim,
        value_dim,
    )


def hybrid_state_bytes(hf_config, capacity: int, dtype: str = "fp32") -> int:
    """返回 ``capacity`` 份指定格式 GDN state 的字节数。

    活动态、GPU 检查点、host 层与 staging 共用 ``CheckpointLayout`` 字段表，同格式时每槽字节相同，
    统一按这一个函数计量。
    """
    if _gdn_dims(hf_config)[0] == 0:
        return 0
    return capacity * CheckpointLayout.from_config(hf_config, dtype).bytes_per_slot()


@dataclass(frozen=True)
class CheckpointLayout:
    """一种检查点格式的字段表：GPU 检查点池、host 池与 staging 都按它分配，三处字段一一对应。

    字段顺序即 ``slot_fields`` / 传输逐字段拷贝的顺序；第 0 个恒为卷积状态。
    """

    dtype: str
    fields: tuple[tuple[str, tuple[int, ...], torch.dtype], ...]

    @classmethod
    def from_config(cls, hf_config, dtype: str = "fp32") -> "CheckpointLayout":
        layers, conv_dim, kernel, value_heads, key_dim, value_dim = _gdn_dims(hf_config)
        return cls(
            dtype,
            checkpoint_fields(dtype, layers, conv_dim, kernel, value_heads, key_dim, value_dim, hf_config.dtype),
        )

    def bytes_per_slot(self) -> int:
        total = 0
        for _, shape, dtype in self.fields:
            count = 1
            for dim in shape:
                count *= dim
            total += count * dtype.itemsize
        return total

    def alloc(
        self, capacity: int, device, *, slot_first: bool, pin_memory: bool = False
    ) -> dict[str, torch.Tensor]:
        """按字段分配 ``capacity`` 槽；GPU 检查点池层维在前（``slot_first=False``），host / staging 槽维在前。"""
        tensors = {}
        for name, shape, dtype in self.fields:
            full = (capacity, *shape) if slot_first else (shape[0], capacity, *shape[1:])
            tensors[name] = torch.empty(full, dtype=dtype, device=device, pin_memory=pin_memory)
        return tensors


def transcode_state(
    src_dtype: str, src: tuple[torch.Tensor, ...], dst_dtype: str, dst: tuple[torch.Tensor, ...]
) -> None:
    """按字段表在两种状态格式之间搬运一份 GDN state；活动态、检查点、host 与 staging 共用。

    ``src`` / ``dst`` 按 ``CheckpointLayout`` 字段顺序、每个字段以层维开头。同格式逐字段拷贝（8-bit
    活动态与同格式检查点之间因此逐位一致）；FP32 → INT8 / FP8 是量化点，反向是反量化点，两者与
    活动态 8-bit 的 decode core 共用同一套每（层，头，v）列 absmax 公式。INT8 与 FP8 之间不直接转换（会叠加
    两次量化误差），由 preflight 拒绝这种组合。
    """
    dst[0].copy_(src[0])
    if src_dtype == dst_dtype:
        for destination, source in zip(dst[1:], src[1:], strict=True):
            destination.copy_(source)
        return
    if src_dtype == "fp32" and dst_dtype in QUANTIZED_CHECKPOINT_DTYPES:
        from operators.recurrent.gdn.cuda.kernel import checkpoint_quantize_state

        checkpoint_quantize_state(src[1], dst[1], dst[2])
        return
    if src_dtype in QUANTIZED_CHECKPOINT_DTYPES and dst_dtype == "fp32":
        from operators.recurrent.gdn.cuda.kernel import checkpoint_dequantize_state

        checkpoint_dequantize_state(src[1], src[2], dst[1])
        return
    raise ValueError(f"不支持的 GDN state 格式转换 {src_dtype!r} -> {dst_dtype!r}")


def host_checkpoint_capacity(hf_config, host_bytes: int, dtype: str = "fp32") -> int:
    """按 Host 字节预算计算 GDN 检查点容量。"""
    if host_bytes < 0:
        raise ValueError(f"hybrid_state_host_bytes 必须非负，实际 {host_bytes}")
    if host_bytes == 0:
        return 0

    per_checkpoint = hybrid_state_bytes(hf_config, 1, dtype)
    if per_checkpoint == 0:
        raise ValueError("模型不含 linear_attention 层，不需要 GDN 检查点 host 池")

    capacity = host_bytes // per_checkpoint
    if capacity < 1:
        raise ValueError(
            f"hybrid_state_host_bytes={host_bytes} 装不下一份 GDN 检查点"
            f"（需要 {per_checkpoint} 字节）；请调高预算或设为 0 关闭 host 层"
        )
    return capacity


class HybridStatePool:
    """固定容量的 active GDN state pool。

    活动态与同格式检查点共用 ``CheckpointLayout`` 字段表（槽维在层维之后）：``"fp32"`` 为
    ``conv_states`` / ``recurrent_states``；``"int8"`` / ``"fp8"`` 为 ``conv_states`` / ``recurrent_q`` /
    ``recurrent_scale``，decode core 每步读 8-bit 负载反量化、更新后按列 absmax 重新量化写回。

    每条序列持有一个「已提交槽」（``slot_for`` 返回它，前缀检查点、swap 与普通前向都只读写
    这一个槽）。开启 MTP 投机时另持 ``spare_slots_per_sequence`` 个备用槽：验证步把第 t 个
    位置之后的状态写进 ``verify_slots`` 的第 t 个槽，接受 n 个 token 后由 ``commit_position``
    把第 n-1 个槽提升为新的已提交槽，其余槽退回备用，不拷贝任何状态。
    """

    def __init__(
        self,
        hf_config,
        capacity: int,
        device: torch.device,
        dtype: str = "fp32",
        spare_slots_per_sequence: int = 0,
    ) -> None:
        if capacity < 1:
            raise ValueError("HybridStatePool capacity 必须 >= 1")
        if _gdn_dims(hf_config)[0] == 0:
            raise ValueError("HybridStatePool 只适用于包含 linear_attention 的模型")
        if spare_slots_per_sequence < 0:
            raise ValueError(f"spare_slots_per_sequence 必须 >= 0，实际 {spare_slots_per_sequence}")
        self.capacity = capacity
        self.dtype = dtype
        self.layout = CheckpointLayout.from_config(hf_config, dtype)
        self._fields = self.layout.alloc(capacity, device, slot_first=False)
        for name, tensor in self._fields.items():
            setattr(self, name, tensor)
        self.spare_slots_per_sequence = spare_slots_per_sequence
        self._sequence_to_slot: dict[int, int] = {}
        self._sequence_to_spares: dict[int, list[int]] = {}
        self._free_slots = deque(range(capacity))

    def slot_fields(self, slot: int) -> tuple[torch.Tensor, ...]:
        """该 active slot 各字段的视图，按 ``CheckpointLayout`` 字段顺序、层维在前。"""
        return tuple(tensor[:, slot] for tensor in self._fields.values())

    def layer_fields(self, layer_id: int) -> tuple[torch.Tensor, ...]:
        """第 ``layer_id`` 个 GDN 层各字段的视图（槽维在前），供 module 绑定。"""
        return tuple(tensor[layer_id] for tensor in self._fields.values())

    @property
    def free_slots(self) -> int:
        """当前可用 active slot 数。"""
        return len(self._free_slots)

    @property
    def can_bind(self) -> bool:
        """空闲槽是否够再绑定一条序列（已提交槽加全部验证备用槽）。"""
        return len(self._free_slots) >= 1 + self.spare_slots_per_sequence

    def slot_ids_for_with_new(
        self,
        sequence_ids: list[int],
        overwritten_ids: Container[int] = frozenset(),
    ) -> tuple[list[int], tuple[bool, ...]]:
        """取得 slot 编号，并标记本次新分配项。

        Args:
            sequence_ids: 本批请求 id。
            overwritten_ids: 调用方保证在任何前向读取前整片覆盖其 slot 的请求；它们新分配的
                slot 跳过清零。
        """
        slots = []
        newly_allocated = []

        for sequence_id in sequence_ids:
            slot = self._sequence_to_slot.get(sequence_id)
            is_new = slot is None
            if slot is None:
                slot = self._bind_new_slot(sequence_id, zero=sequence_id not in overwritten_ids)

            slots.append(slot)
            newly_allocated.append(is_new)

        return slots, tuple(newly_allocated)

    def _bind_new_slot(self, sequence_id: int, *, zero: bool) -> int:
        needed = 1 + self.spare_slots_per_sequence
        if len(self._free_slots) < needed:
            raise RuntimeError(f"GDN state pool 容量 {self.capacity} 已满；请降低 max_num_seqs 或结束现有请求")
        slot = self._free_slots.popleft()
        # 备用槽内容在验证步被整片覆盖后才会被读，不需要清零。
        if self.spare_slots_per_sequence:
            self._sequence_to_spares[sequence_id] = [
                self._free_slots.popleft() for _ in range(self.spare_slots_per_sequence)
            ]
        # 从零开始的请求依赖零初值；整片覆盖的 restore 不读它，清零只是多一次 memset。
        if zero:
            # 8-bit 下负载与缩放因子同时清零：反量化结果为 0，与 FP32 零初值一致。
            for field in self.slot_fields(slot):
                field.zero_()
        self._sequence_to_slot[sequence_id] = slot
        return slot

    def slot_for(self, sequence_id: int) -> int:
        """返回已绑定 slot，不隐式创建。"""
        slot = self._sequence_to_slot.get(sequence_id)
        if slot is None:
            raise RuntimeError(f"seq {sequence_id} 没有已分配的 GDN state slot")
        return slot

    def verify_slots(self, sequence_id: int) -> list[int]:
        """返回一次验证步的 1+k 个写入槽：第 0 个是已提交槽，其后是备用槽。"""
        return [self.slot_for(sequence_id), *self._sequence_to_spares.get(sequence_id, ())]

    def commit_position(self, sequence_id: int, position: int) -> int:
        """验证步接受到第 ``position`` 个位置（0 基）后，把该位置的槽提升为已提交槽。

        Returns:
            新的已提交槽编号。
        """
        slots = self.verify_slots(sequence_id)
        if not 0 <= position < len(slots):
            raise ValueError(f"seq {sequence_id} 的提交位置 {position} 超出 {len(slots)} 个验证槽")
        committed = slots.pop(position)
        self._sequence_to_slot[sequence_id] = committed
        if self.spare_slots_per_sequence:
            self._sequence_to_spares[sequence_id] = slots
        return committed

    def reserve_slot(self, sequence_id: int) -> int:
        """为 restore 预留 active slot，不清零。

        调用方必须在任何前向读取前整片覆盖该 slot；失败或取消时只能归还 slot，不能把它交给
        前向。旧内容仍可能被上一持有者的 kernel 访问，覆盖写入需排在 compute stream 之后。
        """
        if sequence_id in self._sequence_to_slot:
            raise RuntimeError(f"seq {sequence_id} 已拥有 GDN state slot，不能重复 reserve")
        return self._bind_new_slot(sequence_id, zero=False)

    def release_slot(self, sequence_id: int, expected_slot: int) -> None:
        """按 sequence/slot 身份释放，拒绝 stale release。"""
        actual_slot = self._sequence_to_slot.get(sequence_id)
        if actual_slot != expected_slot:
            raise RuntimeError(
                f"seq {sequence_id} 的 GDN slot 应为 {expected_slot}，实际 {actual_slot}；拒绝 stale release"
            )
        self._sequence_to_slot.pop(sequence_id)
        self._free_slots.append(expected_slot)
        self._free_slots.extend(self._sequence_to_spares.pop(sequence_id, ()))

    def release_slot_if_owned(self, sequence_id: int, expected_slot: int) -> bool:
        """仅在身份仍匹配时释放 slot。"""
        if self._sequence_to_slot.get(sequence_id) != expected_slot:
            return False
        self.release_slot(sequence_id, expected_slot)
        return True

    def release(self, sequence_ids: list[int]) -> None:
        """释放请求持有的 active slot。"""
        for sequence_id in sequence_ids:
            slot = self._sequence_to_slot.get(sequence_id)
            if slot is not None:
                self.release_slot(sequence_id, slot)


class HybridStateCheckpointPool:
    """设备侧 GDN prefix checkpoint 存储。

    ``"fp32"`` 字段为 ``conv_states`` / ``recurrent_states``；``"int8"`` / ``"fp8"`` 为 ``conv_states`` /
    ``recurrent_q`` / ``recurrent_scale``（每（层，头，v）一个缩放因子），不存在 ``recurrent_states``。
    """

    def __init__(
        self,
        hf_config,
        capacity: int,
        device: torch.device,
        dtype: str = "fp32",
    ) -> None:
        if capacity < 1:
            raise ValueError("HybridStateCheckpointPool capacity 必须 >= 1")
        if _gdn_dims(hf_config)[0] == 0:
            raise ValueError("HybridStateCheckpointPool 只适用于包含 linear_attention 的模型")
        self.capacity = capacity
        self.dtype = dtype
        self.layout = CheckpointLayout.from_config(hf_config, dtype)
        # active 与 FP32 检查点同 layout；槽维在层维之后，与 active pool 一致。
        self._fields = self.layout.alloc(capacity, device, slot_first=False)
        for name, tensor in self._fields.items():
            setattr(self, name, tensor)

    def slot_fields(self, checkpoint_slot: int) -> tuple[torch.Tensor, ...]:
        """该槽各字段的视图，按 ``CheckpointLayout`` 字段顺序；传输层逐字段字节拷贝。"""
        self._check_slot(checkpoint_slot)
        return tuple(tensor[:, checkpoint_slot] for tensor in self._fields.values())

    def _check_slot(self, checkpoint_slot: int) -> None:
        if not 0 <= checkpoint_slot < self.capacity:
            raise IndexError(f"GDN 检查点槽位 {checkpoint_slot} 越界，容量 {self.capacity}")

    def save_from_slot(
        self,
        pool: HybridStatePool,
        state_slot: int,
        checkpoint_slot: int,
    ) -> None:
        """把指定 active slot 保存到 GPU checkpoint slot。

        投机验证会同时产生多个位置的状态；调用方必须传入待发布边界对应的物理槽，不能默认使用
        请求最终提交的槽。
        """
        if not 0 <= state_slot < pool.capacity:
            raise IndexError(f"GDN active 槽位 {state_slot} 越界，容量 {pool.capacity}")
        transcode_state(pool.dtype, pool.slot_fields(state_slot), self.dtype, self.slot_fields(checkpoint_slot))

    def save_from(
        self,
        pool: HybridStatePool,
        sequence_id: int,
        checkpoint_slot: int,
    ) -> None:
        """保存请求当前已提交的 GDN state。"""
        self.save_from_slot(pool, pool.slot_for(sequence_id), checkpoint_slot)

    def load_into(
        self,
        pool: HybridStatePool,
        sequence_id: int,
        checkpoint_slot: int,
    ) -> None:
        """恢复检查点到请求的 active slot。"""
        slot = pool.slot_for(sequence_id)
        transcode_state(self.dtype, self.slot_fields(checkpoint_slot), pool.dtype, pool.slot_fields(slot))


def bind_hybrid_state_to_modules(model, pool: HybridStatePool) -> int:
    """按执行顺序将 GDN module 绑定到对应 layer state。"""
    layer_id = 0
    for module in model.modules():
        if hasattr(module, "conv_state_cache") and hasattr(module, "recurrent_state_cache"):
            fields = pool.layer_fields(layer_id)
            module.conv_state_cache = fields[0]
            module.recurrent_state_cache = fields[1]
            # FP32 活动态没有缩放因子；空张量表示「recurrent_state_cache 就是 FP32 状态本身」。
            module.recurrent_scale_cache = (
                fields[2] if pool.dtype in QUANTIZED_CHECKPOINT_DTYPES else torch.tensor([])
            )
            layer_id += 1

    if layer_id != pool.conv_states.shape[0]:
        raise RuntimeError(f"GDN state 绑定层数应为 {pool.conv_states.shape[0]}，实际 {layer_id}")
    return layer_id


def bind_hybrid_checkpoints_to_modules(model, checkpoints: HybridStateCheckpointPool) -> int:
    """按执行顺序把检查点池的每层视图绑定给 GDN module，供 in_kernel 前向中途导出直接写入。

    8-bit 池绑定负载与缩放因子：导出 kernel 在旁路里就地量化（与 ``transcode_state`` 同一语义），
    所以 in_kernel 导出点是 8-bit 格式下的另一个编码写入口，不经过 ``transcode_state``。
    """
    quantized = checkpoints.dtype in QUANTIZED_CHECKPOINT_DTYPES
    layer_id = 0
    for module in model.modules():
        if hasattr(module, "checkpoint_conv_states") and hasattr(module, "checkpoint_recurrent_states"):
            module.checkpoint_conv_states = checkpoints.conv_states[layer_id]
            if quantized:
                module.checkpoint_recurrent_states = checkpoints.recurrent_q[layer_id]
                module.checkpoint_recurrent_scales = checkpoints.recurrent_scale[layer_id]
            else:
                module.checkpoint_recurrent_states = checkpoints.recurrent_states[layer_id]
                module.checkpoint_recurrent_scales = torch.tensor([])
            layer_id += 1

    if layer_id != checkpoints.conv_states.shape[0]:
        raise RuntimeError(f"GDN 检查点池绑定层数应为 {checkpoints.conv_states.shape[0]}，实际 {layer_id}")
    return layer_id
