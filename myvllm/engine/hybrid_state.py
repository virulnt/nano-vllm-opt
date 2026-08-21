"""Qwen3.5 GDN persistent conv/recurrent state layout and sequence ownership."""

from collections import deque

import torch


def _gdn_dims(hf_config, world_size: int = 1) -> tuple[int, int, int, int, int, int]:
    """返回 GDN layers、conv channels、kernel、V heads、K dim、V dim。"""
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
    return num_layers, conv_dim, hf_config.linear_conv_kernel_dim, value_heads, key_dim, value_dim


def hybrid_state_bytes(hf_config, capacity: int, world_size: int = 1) -> int:
    """返回给定 active-sequence capacity 的 GDN state pool 字节数。"""
    layers, conv_dim, kernel, value_heads, key_dim, value_dim = _gdn_dims(hf_config, world_size)
    conv = layers * capacity * conv_dim * kernel * hf_config.dtype.itemsize
    recurrent = layers * capacity * value_heads * key_dim * value_dim * torch.float32.itemsize
    return conv + recurrent


class HybridStatePool:
    """固定容量 GDN state pool，并可按物理 KV block 保存 prefix 边界快照。

    active slot 属于请求；prefix slot 与物理 KV block 同编号、同生命周期。prefix
    快照保持原始 dtype，不做额外量化，否则命中与完整 prefill 会产生新的数值契约。
    """

    def __init__(self, hf_config, capacity: int, device: torch.device, world_size: int = 1) -> None:
        if capacity < 1:
            raise ValueError("HybridStatePool capacity 必须 >= 1")
        layers, conv_dim, kernel, value_heads, key_dim, value_dim = _gdn_dims(hf_config, world_size)
        if layers == 0:
            raise ValueError("HybridStatePool 只适用于包含 linear_attention 的模型")
        self.capacity = capacity
        self.conv_states = torch.empty(
            layers,
            capacity,
            conv_dim,
            kernel,
            dtype=hf_config.dtype,
            device=device,
        )
        self.recurrent_states = torch.empty(
            layers,
            capacity,
            value_heads,
            key_dim,
            value_dim,
            dtype=torch.float32,
            device=device,
        )
        self._sequence_to_slot: dict[int, int] = {}
        self._free_slots = deque(range(capacity))
        self.prefix_conv_states: torch.Tensor | None = None
        self.prefix_recurrent_states: torch.Tensor | None = None
        self._prefix_hashes: list[int] = []

    def slots_for_with_new(self, sequence_ids: list[int]) -> tuple[torch.Tensor, tuple[bool, ...]]:
        """取得批次 state slots，并标出本次新建、已清零的 slot。"""
        slots = []
        newly_allocated = []
        for sequence_id in sequence_ids:
            slot = self._sequence_to_slot.get(sequence_id)
            is_new = slot is None
            if slot is None:
                if not self._free_slots:
                    raise RuntimeError(
                        f"GDN state pool 容量 {self.capacity} 已满；请降低 max_num_seqs 或结束现有请求"
                    )
                slot = self._free_slots.popleft()
                self.conv_states[:, slot].zero_()
                self.recurrent_states[:, slot].zero_()
                self._sequence_to_slot[sequence_id] = slot
            slots.append(slot)
            newly_allocated.append(is_new)
        return (
            torch.tensor(slots, dtype=torch.int64, device=self.conv_states.device),
            tuple(newly_allocated),
        )

    def slots_for(self, sequence_ids: list[int]) -> torch.Tensor:
        """取得批次 state slots；新分配或复用的 slot 在暴露前整层清零。"""
        slots, _ = self.slots_for_with_new(sequence_ids)
        return slots

    def allocate_prefix_cache(self, num_blocks: int) -> None:
        """按物理 KV block 一一分配原始 GDN state 快照页。"""
        if num_blocks < 1:
            raise ValueError("GDN prefix state cache 至少需要一个 block")
        if self.prefix_conv_states is not None:
            raise RuntimeError("GDN prefix state cache 已分配")
        self.prefix_conv_states = torch.empty(
            self.conv_states.shape[0],
            num_blocks,
            *self.conv_states.shape[2:],
            dtype=self.conv_states.dtype,
            device=self.conv_states.device,
        )
        self.prefix_recurrent_states = torch.empty(
            self.recurrent_states.shape[0],
            num_blocks,
            *self.recurrent_states.shape[2:],
            dtype=self.recurrent_states.dtype,
            device=self.recurrent_states.device,
        )
        self._prefix_hashes = [-1] * num_blocks

    def capture_prefix(self, sequence_id: int, block_id: int, content_hash: int) -> None:
        """把请求当前 GDN state 保存到同编号 KV block 的 prefix 快照页。"""
        if self.prefix_conv_states is None or self.prefix_recurrent_states is None:
            raise RuntimeError("GDN prefix state cache 未分配")
        if not 0 <= block_id < len(self._prefix_hashes):
            raise IndexError(f"GDN prefix block_id 越界: {block_id}")
        slot = self.slot_for(sequence_id)
        self.prefix_conv_states[:, block_id].copy_(self.conv_states[:, slot], non_blocking=True)
        self.prefix_recurrent_states[:, block_id].copy_(self.recurrent_states[:, slot], non_blocking=True)
        self._prefix_hashes[block_id] = content_hash

    def restore_prefix(self, sequence_id: int, block_id: int, content_hash: int) -> None:
        """把命中 block 的 GDN state 恢复到刚分配的请求 slot。"""
        if self.prefix_conv_states is None or self.prefix_recurrent_states is None:
            raise RuntimeError("GDN prefix state cache 未分配")
        if not 0 <= block_id < len(self._prefix_hashes):
            raise IndexError(f"GDN prefix block_id 越界: {block_id}")
        actual_hash = self._prefix_hashes[block_id]
        if actual_hash != content_hash:
            raise RuntimeError(
                f"GDN prefix state 与 KV 内容身份不一致：block={block_id}, "
                f"期望 hash={content_hash}, 实际 hash={actual_hash}"
            )
        slot = self.slot_for(sequence_id)
        self.conv_states[:, slot].copy_(self.prefix_conv_states[:, block_id], non_blocking=True)
        self.recurrent_states[:, slot].copy_(self.prefix_recurrent_states[:, block_id], non_blocking=True)

    def slot_for(self, sequence_id: int) -> int:
        """返回已绑定请求的 slot；swap 不得隐式新建空 state。"""
        slot = self._sequence_to_slot.get(sequence_id)
        if slot is None:
            raise RuntimeError(f"seq {sequence_id} 没有已分配的 GDN state slot")
        return slot

    def reserve_slot(self, sequence_id: int) -> int:
        """为 restore 预留并清零一个新 slot，尚未绑定给可执行 batch。"""
        if sequence_id in self._sequence_to_slot:
            raise RuntimeError(f"seq {sequence_id} 已拥有 GDN state slot，不能重复 reserve")
        return int(self.slots_for([sequence_id]).item())

    def release_slot(self, sequence_id: int, expected_slot: int) -> None:
        """按身份释放 slot，拒绝旧 generation 误释放已复用的资源。"""
        actual_slot = self._sequence_to_slot.get(sequence_id)
        if actual_slot != expected_slot:
            raise RuntimeError(
                f"seq {sequence_id} 的 GDN slot 应为 {expected_slot}，实际 {actual_slot}；拒绝 stale release"
            )
        self._sequence_to_slot.pop(sequence_id)
        self._free_slots.append(expected_slot)

    def release_slot_if_owned(self, sequence_id: int, expected_slot: int) -> bool:
        """失败清理只释放身份仍精确匹配的 slot，绝不触碰已被其他请求复用的资源。"""
        if self._sequence_to_slot.get(sequence_id) != expected_slot:
            return False
        self._sequence_to_slot.pop(sequence_id)
        self._free_slots.append(expected_slot)
        return True

    def release(self, sequence_ids: list[int]) -> None:
        """释放请求的 slot；下一次分配会在返回前清除残留 state。"""
        for sequence_id in sequence_ids:
            slot = self._sequence_to_slot.get(sequence_id)
            if slot is not None:
                self.release_slot(sequence_id, slot)


def bind_hybrid_state_to_modules(model, pool: HybridStatePool) -> int:
    """按执行顺序将每个 GDN module 绑定到独立 layer slice。"""
    layer_id = 0
    for module in model.modules():
        if hasattr(module, "conv_state_cache") and hasattr(module, "recurrent_state_cache"):
            module.conv_state_cache = pool.conv_states[layer_id]
            module.recurrent_state_cache = pool.recurrent_states[layer_id]
            layer_id += 1
    if layer_id != pool.conv_states.shape[0]:
        raise RuntimeError(f"GDN state 绑定层数应为 {pool.conv_states.shape[0]}，实际 {layer_id}")
    return layer_id
