"""Qwen3.5 GDN state layout 与 sequence slot 管理。"""

from collections import deque
from collections.abc import Container
from dataclasses import dataclass

import torch

from operators.recurrent.gdn.checkpoint_contracts import checkpoint_fields


def _gdn_dims(hf_config, world_size: int = 1) -> tuple[int, int, int, int, int, int]:
    """返回 GDN state geometry。"""
    layer_types = getattr(hf_config, "layer_types", ())
    num_layers = sum(layer_type == "linear_attention" for layer_type in layer_types)
    if num_layers == 0:
        return 0, 0, 0, 0, 0, 0
    if world_size != 1:
        raise ValueError("Qwen3.5 GDN state 首阶段只支持 tensor_parallel_size=1")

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


def hybrid_state_bytes(hf_config, capacity: int, world_size: int = 1) -> int:
    """返回指定 capacity 的 GDN state 字节数。"""
    layers, conv_dim, kernel, value_heads, key_dim, value_dim = _gdn_dims(hf_config, world_size)
    conv = layers * capacity * conv_dim * kernel * hf_config.dtype.itemsize
    recurrent = layers * capacity * value_heads * key_dim * value_dim * torch.float32.itemsize
    return conv + recurrent


@dataclass(frozen=True)
class CheckpointLayout:
    """一种检查点格式的字段表：GPU 检查点池、host 池与 staging 都按它分配，三处字段一一对应。

    字段顺序即 ``slot_fields`` / 传输逐字段拷贝的顺序；第 0 个恒为卷积状态。
    """

    dtype: str
    fields: tuple[tuple[str, tuple[int, ...], torch.dtype], ...]

    @classmethod
    def from_config(cls, hf_config, dtype: str = "fp32", world_size: int = 1) -> "CheckpointLayout":
        layers, conv_dim, kernel, value_heads, key_dim, value_dim = _gdn_dims(hf_config, world_size)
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


def hybrid_checkpoint_bytes(hf_config, capacity: int, dtype: str = "fp32", world_size: int = 1) -> int:
    """返回 ``capacity`` 份指定格式检查点的字节数；活动态字节仍用 ``hybrid_state_bytes``。"""
    if _gdn_dims(hf_config, world_size)[0] == 0:
        return 0
    return capacity * CheckpointLayout.from_config(hf_config, dtype, world_size).bytes_per_slot()


def encode_state(
    dtype: str, conv_src: torch.Tensor, recurrent_src: torch.Tensor, dst: tuple[torch.Tensor, ...]
) -> None:
    """FP32 活动态 → 检查点字段：INT8 格式下唯一的量化点（步末保存与 CPU 层兜底写入共用）。

    ``conv_src`` / ``recurrent_src`` 与 ``dst`` 的每个字段都以层维开头；``dst`` 按 ``CheckpointLayout`` 字段顺序。
    """
    dst[0].copy_(conv_src)
    if dtype == "fp32":
        dst[1].copy_(recurrent_src)
        return
    from operators.recurrent.gdn.cuda.kernel import checkpoint_quantize_state

    checkpoint_quantize_state(recurrent_src, dst[1], dst[2])


def decode_state(
    dtype: str, src: tuple[torch.Tensor, ...], conv_dst: torch.Tensor, recurrent_dst: torch.Tensor
) -> None:
    """检查点字段 → FP32 活动态：INT8 格式下唯一的反量化点（GPU 命中载入与 host 恢复共用）。"""
    conv_dst.copy_(src[0])
    if dtype == "fp32":
        recurrent_dst.copy_(src[1])
        return
    from operators.recurrent.gdn.cuda.kernel import checkpoint_dequantize_state

    checkpoint_dequantize_state(src[1], src[2], recurrent_dst)


def host_checkpoint_capacity(hf_config, host_bytes: int, world_size: int = 1, dtype: str = "fp32") -> int:
    """按 Host 字节预算计算 GDN 检查点容量。"""
    if host_bytes < 0:
        raise ValueError(f"hybrid_state_host_bytes 必须非负，实际 {host_bytes}")
    if host_bytes == 0:
        return 0

    per_checkpoint = hybrid_checkpoint_bytes(hf_config, 1, dtype, world_size)
    if per_checkpoint == 0:
        raise ValueError("模型不含 linear_attention 层，不需要 GDN 检查点 host 池")

    capacity = host_bytes // per_checkpoint
    if capacity < 1:
        raise ValueError(
            f"hybrid_state_host_bytes={host_bytes} 装不下一份 GDN 检查点"
            f"（需要 {per_checkpoint} 字节）；请调高预算或设为 0 关闭 host 层"
        )
    return capacity


def _alloc_state_tensors(
    hf_config,
    capacity: int,
    device: torch.device,
    world_size: int,
    owner: str,
):
    """按统一 layout 分配 conv/recurrent state。"""
    if capacity < 1:
        raise ValueError(f"{owner} capacity 必须 >= 1")

    layers, conv_dim, kernel, value_heads, key_dim, value_dim = _gdn_dims(hf_config, world_size)
    if layers == 0:
        raise ValueError(f"{owner} 只适用于包含 linear_attention 的模型")

    # active 与 checkpoint pool 共用相同 layout 和 dtype。
    conv_states = torch.empty(
        layers,
        capacity,
        conv_dim,
        kernel,
        dtype=hf_config.dtype,
        device=device,
    )
    recurrent_states = torch.empty(
        layers,
        capacity,
        value_heads,
        key_dim,
        value_dim,
        dtype=torch.float32,
        device=device,
    )
    return conv_states, recurrent_states


class HybridStatePool:
    """固定容量的 active GDN state pool。"""

    def __init__(
        self,
        hf_config,
        capacity: int,
        device: torch.device,
        world_size: int = 1,
    ) -> None:
        self.capacity = capacity
        self.conv_states, self.recurrent_states = _alloc_state_tensors(
            hf_config, capacity, device, world_size, "HybridStatePool"
        )
        self._sequence_to_slot: dict[int, int] = {}
        self._free_slots = deque(range(capacity))

    @property
    def free_slots(self) -> int:
        """当前可用 active slot 数。"""
        return len(self._free_slots)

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
        if not self._free_slots:
            raise RuntimeError(f"GDN state pool 容量 {self.capacity} 已满；请降低 max_num_seqs 或结束现有请求")
        slot = self._free_slots.popleft()
        # 从零开始的请求依赖零初值；整片覆盖的 restore 不读它，清零只是多一次 memset。
        if zero:
            self.conv_states[:, slot].zero_()
            self.recurrent_states[:, slot].zero_()
        self._sequence_to_slot[sequence_id] = slot
        return slot

    def slots_for_with_new(self, sequence_ids: list[int]) -> tuple[torch.Tensor, tuple[bool, ...]]:
        """返回 slot Tensor，并标记本次新分配项。"""
        slots, newly_allocated = self.slot_ids_for_with_new(sequence_ids)
        device = self.conv_states.device

        if device.type != "cuda":
            return torch.tensor(slots, dtype=torch.int64, device="cpu"), newly_allocated

        # CUDA metadata 通过 pinned host 异步上传。
        host = torch.tensor(slots, dtype=torch.int64, device="cpu", pin_memory=True)
        return host.to(device, non_blocking=True), newly_allocated

    def slots_for(self, sequence_ids: list[int]) -> torch.Tensor:
        """取得批次 state slot。"""
        slots, _ = self.slots_for_with_new(sequence_ids)
        return slots

    def slot_for(self, sequence_id: int) -> int:
        """返回已绑定 slot，不隐式创建。"""
        slot = self._sequence_to_slot.get(sequence_id)
        if slot is None:
            raise RuntimeError(f"seq {sequence_id} 没有已分配的 GDN state slot")
        return slot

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

    ``"fp32"`` 字段为 ``conv_states`` / ``recurrent_states``；``"int8"`` 为 ``conv_states`` /
    ``recurrent_q`` / ``recurrent_scale``（每（层，头，v）一个缩放因子），不存在 ``recurrent_states``。
    """

    def __init__(
        self,
        hf_config,
        capacity: int,
        device: torch.device,
        world_size: int = 1,
        dtype: str = "fp32",
    ) -> None:
        if capacity < 1:
            raise ValueError("HybridStateCheckpointPool capacity 必须 >= 1")
        if _gdn_dims(hf_config, world_size)[0] == 0:
            raise ValueError("HybridStateCheckpointPool 只适用于包含 linear_attention 的模型")
        self.capacity = capacity
        self.dtype = dtype
        self.layout = CheckpointLayout.from_config(hf_config, dtype, world_size)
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

    def save_from(
        self,
        pool: HybridStatePool,
        sequence_id: int,
        checkpoint_slot: int,
    ) -> None:
        """保存请求当前 GDN state。"""
        fields = self.slot_fields(checkpoint_slot)
        slot = pool.slot_for(sequence_id)
        encode_state(self.dtype, pool.conv_states[:, slot], pool.recurrent_states[:, slot], fields)

    def load_into(
        self,
        pool: HybridStatePool,
        sequence_id: int,
        checkpoint_slot: int,
    ) -> None:
        """恢复检查点到请求的 active slot。"""
        fields = self.slot_fields(checkpoint_slot)
        slot = pool.slot_for(sequence_id)
        decode_state(self.dtype, fields, pool.conv_states[:, slot], pool.recurrent_states[:, slot])


def bind_hybrid_state_to_modules(model, pool: HybridStatePool) -> int:
    """按执行顺序将 GDN module 绑定到对应 layer state。"""
    layer_id = 0
    for module in model.modules():
        if hasattr(module, "conv_state_cache") and hasattr(module, "recurrent_state_cache"):
            module.conv_state_cache = pool.conv_states[layer_id]
            module.recurrent_state_cache = pool.recurrent_states[layer_id]
            layer_id += 1

    if layer_id != pool.conv_states.shape[0]:
        raise RuntimeError(f"GDN state 绑定层数应为 {pool.conv_states.shape[0]}，实际 {layer_id}")
    return layer_id


def bind_hybrid_checkpoints_to_modules(model, checkpoints: HybridStateCheckpointPool) -> int:
    """按执行顺序把检查点池的每层视图绑定给 GDN module，供 in_kernel 前向中途导出直接写入。

    INT8 池绑定负载与缩放因子：导出 kernel 在旁路里就地量化（与 ``encode_state`` 同一语义），
    所以 in_kernel 导出点是 INT8 格式下的第三个编码写入口，不经过 ``encode_state``。
    """
    int8 = checkpoints.dtype == "int8"
    layer_id = 0
    for module in model.modules():
        if hasattr(module, "checkpoint_conv_states") and hasattr(module, "checkpoint_recurrent_states"):
            module.checkpoint_conv_states = checkpoints.conv_states[layer_id]
            if int8:
                module.checkpoint_recurrent_states = checkpoints.recurrent_q[layer_id]
                module.checkpoint_recurrent_scales = checkpoints.recurrent_scale[layer_id]
            else:
                module.checkpoint_recurrent_states = checkpoints.recurrent_states[layer_id]
                module.checkpoint_recurrent_scales = torch.tensor([])
            layer_id += 1

    if layer_id != checkpoints.conv_states.shape[0]:
        raise RuntimeError(f"GDN 检查点池绑定层数应为 {checkpoints.conv_states.shape[0]}，实际 {layer_id}")
    return layer_id
