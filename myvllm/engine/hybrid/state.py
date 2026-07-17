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


def host_checkpoint_capacity(hf_config, host_bytes: int, world_size: int = 1) -> int:
    """按字节预算换算 CPU 侧 GDN 检查点份数；正预算装不下一份即报错。

    一份快照的字节数与它覆盖多少 token 无关，所以容量就是一次整除，没有碎片可谈。
    **不向下凑合、也不向上取整**：正预算连一份都装不下时，静默给出容量 0 会让 host
    层看起来开着却永远不发布任何东西，配置错误要到跑完一整轮 benchmark 才发现。
    """
    if host_bytes < 0:
        raise ValueError(f"hybrid_state_host_bytes 必须非负，实际 {host_bytes}")
    if host_bytes == 0:
        return 0
    per_checkpoint = hybrid_state_bytes(hf_config, 1, world_size)
    if per_checkpoint == 0:
        raise ValueError("模型不含 linear_attention 层，不需要 GDN 检查点 host 池")
    capacity = host_bytes // per_checkpoint
    if capacity < 1:
        raise ValueError(
            f"hybrid_state_host_bytes={host_bytes} 装不下一份 GDN 检查点（需要 {per_checkpoint} 字节）；"
            "请调高预算或设为 0 关闭 host 层"
        )
    return capacity


def _alloc_state_tensors(hf_config, capacity: int, device: torch.device, world_size: int, owner: str):
    """按 GDN geometry 分配 ``(conv_states, recurrent_states)``。

    active pool 与 checkpoint pool 必须逐维相同——一份检查点就是某个 active slot 的
    完整快照，两边各算一遍就多一个会漂移的事实源。dtype 也在这里定死：conv 跟随模型
    dtype、recurrent 恒为 FP32，任何一侧改动都会让恢复出来的 state 不再逐位一致。
    """
    if capacity < 1:
        raise ValueError(f"{owner} capacity 必须 >= 1")
    layers, conv_dim, kernel, value_heads, key_dim, value_dim = _gdn_dims(hf_config, world_size)
    if layers == 0:
        raise ValueError(f"{owner} 只适用于包含 linear_attention 的模型")
    # conv_states      (layers, capacity, conv_dim, kernel)
    # recurrent_states (layers, capacity, value_heads, key_dim, value_dim)
    conv_states = torch.empty(layers, capacity, conv_dim, kernel, dtype=hf_config.dtype, device=device)
    recurrent_states = torch.empty(
        layers, capacity, value_heads, key_dim, value_dim, dtype=torch.float32, device=device
    )
    return conv_states, recurrent_states


class HybridStatePool:
    """固定容量 GDN state pool，slot 归请求所有。

    recurrent state 的身份是「到第 N 个 token 为止的全部历史」这一个前缀点，而 KV
    block 的身份是「这一段 token」这一个区间。按物理 block 逐一保存 state 快照是把
    前缀点身份塞进区间身份，既是范畴错误，代价也不可行（每份 state 与上下文无关地
    恒为 49.5 MiB）。GDN prefix 复用因此走独立的 ``HybridStateCheckpointPool``，
    间隔由 ``Config.hybrid_state_cache_interval`` 单独给定，与 KV page size 解耦。
    """

    def __init__(self, hf_config, capacity: int, device: torch.device, world_size: int = 1) -> None:
        self.capacity = capacity
        self.conv_states, self.recurrent_states = _alloc_state_tensors(
            hf_config, capacity, device, world_size, "HybridStatePool"
        )
        self._sequence_to_slot: dict[int, int] = {}
        self._free_slots = deque(range(capacity))

    @property
    def free_slots(self) -> int:
        """尚未绑定给任何请求的 active slot 数；准入据此判断能否再收一个恢复。"""
        return len(self._free_slots)

    def slot_ids_for_with_new(self, sequence_ids: list[int]) -> tuple[list[int], tuple[bool, ...]]:
        """取得批次 state slot 的 host 编号，并标出本次新建、已清零的 slot。

        账本、清零与满池语义是唯一实现；`slots_for_with_new` / `reserve_slot` 都经这里。满池时
        不回滚同一批里已分配的槽位（与旧接口一致），调用方按异常处理。
        """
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
        return slots, tuple(newly_allocated)

    def slots_for_with_new(self, sequence_ids: list[int]) -> tuple[torch.Tensor, tuple[bool, ...]]:
        """`slot_ids_for_with_new` 的 Tensor 物化：pool 在 CUDA 上时经 pinned host 异步上传。

        只给 prefill 与尚未接 persistent decode metadata 的路径用；目标 device 取 pool 自己的
        device 而不是默认 device——worker 构造期默认 device 是 CUDA，CPU pool 在那时会误建 pinned
        CUDA Tensor。
        """
        slots, newly_allocated = self.slot_ids_for_with_new(sequence_ids)
        device = self.conv_states.device
        if device.type != "cuda":
            return torch.tensor(slots, dtype=torch.int64, device="cpu"), newly_allocated
        host = torch.tensor(slots, dtype=torch.int64, device="cpu", pin_memory=True)
        return host.to(device, non_blocking=True), newly_allocated

    def slots_for(self, sequence_ids: list[int]) -> torch.Tensor:
        """取得批次 state slots；新分配或复用的 slot 在暴露前整层清零。"""
        slots, _ = self.slots_for_with_new(sequence_ids)
        return slots

    def slot_for(self, sequence_id: int) -> int:
        """返回已绑定请求的 slot；swap 不得隐式新建空 state。"""
        slot = self._sequence_to_slot.get(sequence_id)
        if slot is None:
            raise RuntimeError(f"seq {sequence_id} 没有已分配的 GDN state slot")
        return slot

    def reserve_slot(self, sequence_id: int) -> int:
        """为 restore 预留并清零一个新 slot，尚未绑定给可执行 batch；直接返回 host 编号。"""
        if sequence_id in self._sequence_to_slot:
            raise RuntimeError(f"seq {sequence_id} 已拥有 GDN state slot，不能重复 reserve")
        slots, _ = self.slot_ids_for_with_new([sequence_id])
        return slots[0]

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
        self.release_slot(sequence_id, expected_slot)
        return True

    def release(self, sequence_ids: list[int]) -> None:
        """释放请求的 slot；下一次分配会在返回前清除残留 state。"""
        for sequence_id in sequence_ids:
            slot = self._sequence_to_slot.get(sequence_id)
            if slot is not None:
                self.release_slot(sequence_id, slot)


class HybridStateCheckpointPool:
    """GDN 前缀检查点的设备侧存储；槽位身份由 ``HybridStateIndex`` 在主机侧持有。

    geometry 与 ``HybridStatePool`` 完全相同——一个检查点就是某个 active slot 在
    某一步前向之后的完整快照。这里不做任何 dtype 转换：conv 保持模型 dtype、
    recurrent 保持 FP32，载入后必须与「一路算过来」逐位一致，否则命中前缀的输出
    会与未命中时不同，缓存就不再是纯粹的性能优化。
    """

    def __init__(self, hf_config, capacity: int, device: torch.device, world_size: int = 1) -> None:
        self.capacity = capacity
        self.conv_states, self.recurrent_states = _alloc_state_tensors(
            hf_config, capacity, device, world_size, "HybridStateCheckpointPool"
        )

    def _check_slot(self, checkpoint_slot: int) -> None:
        if not 0 <= checkpoint_slot < self.capacity:
            raise IndexError(f"GDN 检查点槽位 {checkpoint_slot} 越界，容量 {self.capacity}")

    def save_from(self, pool: HybridStatePool, sequence_id: int, checkpoint_slot: int) -> None:
        """把请求当前的 active state 整层快照到检查点槽位。"""
        self._check_slot(checkpoint_slot)
        slot = pool.slot_for(sequence_id)
        self.conv_states[:, checkpoint_slot].copy_(pool.conv_states[:, slot])
        self.recurrent_states[:, checkpoint_slot].copy_(pool.recurrent_states[:, slot])

    def load_into(self, pool: HybridStatePool, sequence_id: int, checkpoint_slot: int) -> None:
        """把检查点整层写进请求的 active slot，覆盖 ``slots_for`` 刚清零的内容。"""
        self._check_slot(checkpoint_slot)
        slot = pool.slot_for(sequence_id)
        pool.conv_states[:, slot].copy_(self.conv_states[:, checkpoint_slot])
        pool.recurrent_states[:, slot].copy_(self.recurrent_states[:, checkpoint_slot])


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
