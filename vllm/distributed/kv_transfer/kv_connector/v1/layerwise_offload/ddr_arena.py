# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host DDR arena & deterministic cross-stage sizing for LayerwiseOffloadConnector."""

from __future__ import annotations

import mmap
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.utils.host_memory import host_registration_ranges, pin_tensor, unpin_tensor
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.core.kv_cache_utils import is_mamba_group
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MultiComponentSpec,
)
from vllm.v1.simple_kv_offload.host_buffer import alloc_host_buffer

from .certification import extract_decoder_unit_key
from .config import LayerwiseOffloadConfig, OffloadGroupRole, classify_layer_role

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def is_offloadable_group(group: KVCacheGroup) -> bool:
    """Return True for non-Mamba device KV groups eligible for Host DDR offload."""
    if (
        not group.kv_cache_specs
        or group.host_resident
        or not group.enable_kv_transfer
        or is_mamba_group(group)
        or issubclass(group.manager_cls, MambaManager)
    ):
        return False
    if issubclass(group.manager_cls, CircularBufferManager):
        raise ValueError("CircularBufferManager KV groups are unsupported.")
    return all(isinstance(s, AttentionSpec) for s in group.kv_cache_specs.values())


def group_required_ddr_blocks(
    group: KVCacheGroup, num_tokens: int, max_in_flight: int
) -> int:
    """Upper bound on live DDR blocks held concurrently by one request in `group`."""
    need = cdiv(num_tokens, int(group.block_size))
    cap = group.manager_cls.max_admission_blocks(
        group.manager_config, int(group.block_size), max_in_flight, num_tokens
    )
    return min(need, cap) if cap is not None else need


@dataclass(frozen=True, slots=True)
class LayerLayoutSpec:
    """Normalized logical & byte geometry for one offloaded Attention layer."""

    layer_name: str
    group_id: int
    role: OffloadGroupRole
    block_size: int
    tokens_per_state: int
    num_heads: int
    num_states: int
    state_bytes: int
    unpadded_page_bytes: int
    page_size_bytes: int
    dtype: torch.dtype
    kv_head_major_slots: bool = False


@dataclass(frozen=True, slots=True)
class OffloadGroupLayout:
    """Deterministic group metadata shared between Scheduler and Worker."""

    cpu_group_idx: int
    gpu_group_idx: int
    role: OffloadGroupRole
    block_size: int
    prefix_cacheable: bool
    page_size_bytes: int
    layer_specs: dict[str, LayerLayoutSpec]


@dataclass(frozen=True, slots=True)
class DDRSizingPlan:
    """Cross-rank deterministic DDR block count & per-group layout."""

    num_ddr_blocks: int
    row_stride_bytes: int
    has_unoffloaded_mamba: bool
    groups: tuple[OffloadGroupLayout, ...]


def _build_layer_layout_spec(
    layer_name: str, group_id: int, group: KVCacheGroup, spec: AttentionSpec
) -> LayerLayoutSpec:
    if isinstance(spec, MultiComponentSpec):
        raise ValueError(f"Unsupported MultiComponentSpec on {layer_name!r}.")
    tps_raw = spec.tokens_per_state
    tps = int(tps_raw)
    if tps != tps_raw or tps <= 0 or spec.block_size % tps != 0:
        raise ValueError(f"Invalid tokens_per_state={tps_raw!r} on {layer_name!r}.")
    num_states = spec.num_states
    num_heads = int(getattr(spec, "num_heads", None) or spec.num_kv_heads)
    page_bytes = int(spec.page_size_bytes)
    head_v = int(getattr(spec, "head_size_v", None) or spec.head_size)
    elem_bytes = torch.empty((), dtype=spec.dtype).element_size()
    real_unpadded = int(getattr(spec, "real_page_size_bytes", page_bytes))
    denom = max(1, num_heads * num_states)
    if real_unpadded % denom == 0:
        state_bytes, unpadded = real_unpadded // denom, real_unpadded
    else:
        state_bytes = (int(spec.head_size) + head_v) * elem_bytes
        unpadded = num_heads * num_states * state_bytes
    if unpadded > page_bytes:
        raise ValueError(f"Invalid page geometry on {layer_name!r}.")
    return LayerLayoutSpec(
        layer_name=layer_name,
        group_id=group_id,
        role=classify_layer_role(layer_name, spec, group.manager_cls, group.role),
        block_size=int(spec.block_size),
        tokens_per_state=tps,
        num_heads=num_heads,
        num_states=num_states,
        state_bytes=state_bytes,
        unpadded_page_bytes=unpadded,
        page_size_bytes=page_bytes,
        dtype=spec.dtype,
        kv_head_major_slots=bool(getattr(spec, "kv_head_major_slots", False)),
    )


def compute_ddr_sizing(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    cfg: LayerwiseOffloadConfig,
    *,
    stage_layers: frozenset[str] | None = None,
) -> DDRSizingPlan:
    """Compute identical `num_ddr_blocks` across Scheduler and all TP/PP Workers."""
    global_groups = tuple(
        kv_cache_config.global_kv_cache_groups or kv_cache_config.kv_cache_groups
    )
    has_mamba = any(
        is_mamba_group(g) or issubclass(g.manager_cls, MambaManager)
        for g in global_groups
        if g.kv_cache_specs
    )
    stages = (
        tuple(s.layers for s in kv_cache_config.pipeline_stages)
        if kv_cache_config.pipeline_stages
        else (frozenset(lname for g in global_groups for lname in g.kv_cache_specs),)
    )

    def _stage_stride(layers_filter: frozenset[str]) -> int:
        max_row = max(
            (
                sum(int(s.page_size_bytes) for s in proj.kv_cache_specs.values())
                for g in global_groups
                if is_offloadable_group(proj := g.for_layers(layers_filter))
            ),
            default=0,
        )
        return round_up(max(max_row, 1), mmap.PAGESIZE)

    max_stage_stride = max((_stage_stride(st) for st in stages), default=mmap.PAGESIZE)
    offload_global = [g for g in global_groups if is_offloadable_group(g)]
    if cfg.num_ddr_blocks is not None:
        num_ddr_blocks = int(cfg.num_ddr_blocks)
    else:
        null_bytes = (
            max_stage_stride
            if getattr(cfg, "has_nixl_dram_export_sibling", False)
            else 0
        )
        usable_bytes = max(0, int(cfg.ddr_capacity_bytes) - null_bytes)
        raw_blocks = usable_bytes // max(1, max_stage_stride)
        if offload_global and raw_blocks < 1:
            raise ValueError(
                f"ddr_capacity_bytes={cfg.ddr_capacity_bytes} < 1 usable DDR block row "
                f"({max_stage_stride} bytes + {null_bytes} reserved null-row bytes)."
            )
        num_ddr_blocks = max(1, raw_blocks)

    model_cfg = getattr(vllm_config, "model_config", None)
    max_model_len = int(getattr(model_cfg, "max_model_len", 0) or 0)
    if cfg.strict_admission_backpressure and offload_global and max_model_len > 0:
        is_gen = getattr(model_cfg, "runner_type", "generate") == "generate"
        max_kv = max(1, max_model_len - 1) if is_gen else max_model_len
        sched_cfg = getattr(vllm_config, "scheduler_config", None)
        max_if = int(
            getattr(vllm_config, "max_in_flight_tokens", 0)
            or getattr(sched_cfg, "max_num_batched_tokens", 0)
            or max_kv
        )
        min_blks = sum(
            group_required_ddr_blocks(g, max_kv, max_if) for g in offload_global
        )
        if num_ddr_blocks < min_blks:
            raise ValueError(
                f"max_model_len={max_model_len} requires {min_blks} DDR blocks, "
                f"exceeding num_ddr_blocks={num_ddr_blocks}."
            )

    local_groups: list[OffloadGroupLayout] = []
    local_max_row = 0
    for g_idx, g in enumerate(global_groups):
        proj = g.for_layers(stage_layers) if stage_layers is not None else g
        if not is_offloadable_group(proj):
            continue
        ordered = [
            n
            for _, _, n in sorted(
                (extract_decoder_unit_key(n, i), i, n)
                for i, n in enumerate(proj.kv_cache_specs)
            )
        ]
        specs_map = {
            lname: _build_layer_layout_spec(
                lname,
                g_idx,
                proj,
                proj.kv_cache_specs[lname],  # type: ignore[arg-type]
            )
            for lname in ordered
        }
        roles = {s.role for s in specs_map.values()}
        g_bytes = sum(s.page_size_bytes for s in specs_map.values())
        local_max_row = max(local_max_row, g_bytes)
        local_groups.append(
            OffloadGroupLayout(
                cpu_group_idx=len(local_groups),
                gpu_group_idx=g_idx,
                role=next(iter(roles)) if len(roles) == 1 else OffloadGroupRole.MAIN,
                block_size=proj.block_size,
                prefix_cacheable=proj.prefix_cacheable,
                page_size_bytes=g_bytes,
                layer_specs=specs_map,
            )
        )

    return DDRSizingPlan(
        num_ddr_blocks=num_ddr_blocks,
        row_stride_bytes=round_up(max(local_max_row, 1), mmap.PAGESIZE),
        has_unoffloaded_mamba=has_mamba,
        groups=tuple(local_groups),
    )


@dataclass(slots=True)
class DDRLayerBuffer:
    """Host DDR views for one logical Attention layer (`0 .. num_ddr_blocks - 1`)."""

    spec: LayerLayoutSpec
    page_view_2d: torch.Tensor
    view_4d: torch.Tensor
    export_view: torch.Tensor = field(default=None)  # type: ignore[assignment]
    is_host_pinned: bool = field(default=False, kw_only=True)
    pinned_host_ptrs: tuple[int, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        if self.export_view is None:
            self.export_view = self.page_view_2d


class DDRArena:
    """Unified Host DDR backing storage overlaying all offloaded KV groups."""

    def __init__(
        self,
        plan: DDRSizingPlan,
        cfg: LayerwiseOffloadConfig,
        gpu_caches: Mapping[str, torch.Tensor],
        *,
        reserve_export_null_row: bool = False,
        token_major: bool = False,
    ) -> None:
        self.plan = plan
        self.cfg = cfg
        self.num_ddr_blocks = plan.num_ddr_blocks
        self.row_stride = plan.row_stride_bytes
        self._reserve_export_null_row = bool(
            reserve_export_null_row
            or getattr(cfg, "has_nixl_dram_export_sibling", False)
        )
        self.num_export_blocks = self.num_ddr_blocks + (
            1 if self._reserve_export_null_row else 0
        )
        self._data_row_offset = self.row_stride if self._reserve_export_null_row else 0
        self.total_bytes = self.num_export_blocks * self.row_stride

        self._pinned_ranges: list[torch.Tensor] = []
        self.is_host_pinned: bool = False
        self.layers: dict[str, DDRLayerBuffer] = {}

        if hasattr(mmap, "MADV_DONTFORK"):
            buf_i8 = alloc_host_buffer(self.total_bytes, cfg.cpu_hugepage_size)
        else:
            aligned = round_up(
                max(self.total_bytes, 1), cfg.cpu_hugepage_size or mmap.PAGESIZE
            )
            buf_i8 = torch.zeros(aligned, dtype=torch.int8, device="cpu")

        if PIN_MEMORY:
            registered: list[torch.Tensor] = []
            try:
                for start, end in host_registration_ranges(
                    [self.total_bytes],
                    self.num_export_blocks,
                    buf_i8.nbytes,
                    page_size=cfg.cpu_hugepage_size or mmap.PAGESIZE,
                ):
                    sub = buf_i8[start:end]
                    pin_tensor(sub)
                    registered.append(sub)
            except Exception:
                for sub in reversed(registered):
                    unpin_tensor(sub)
                raise
            self._pinned_ranges = registered
            self.is_host_pinned = bool(registered)

        pinned_ptrs = tuple(int(sub.data_ptr()) for sub in self._pinned_ranges)
        self._backing_u8: torch.Tensor | None = buf_i8.view(torch.uint8)
        if self._reserve_export_null_row and self.row_stride > 0:
            self._backing_u8[: self.row_stride].zero_()

        for grp in plan.groups:
            cur_off = 0
            for lname, lspec in grp.layer_specs.items():
                if lname in gpu_caches:
                    page_2d = torch.as_strided(
                        self._backing_u8,
                        size=(self.num_ddr_blocks, lspec.page_size_bytes),
                        stride=(self.row_stride, 1),
                        storage_offset=self._data_row_offset + cur_off,
                    )
                    view_4d = torch.as_strided(
                        self._backing_u8,
                        size=(
                            self.num_ddr_blocks,
                            lspec.num_heads,
                            lspec.num_states,
                            lspec.state_bytes,
                        ),
                        stride=(
                            self.row_stride,
                            lspec.num_states * lspec.state_bytes,
                            lspec.state_bytes,
                            1,
                        ),
                        storage_offset=self._data_row_offset + cur_off,
                    )
                    export_view = _build_matching_export_view(
                        self._backing_u8,
                        cur_off,
                        self.num_export_blocks,
                        self.row_stride,
                        lspec,
                        gpu_caches[lname],
                        token_major=token_major,
                    )
                    self.layers[lname] = DDRLayerBuffer(
                        spec=lspec,
                        page_view_2d=page_2d,
                        view_4d=view_4d,
                        export_view=export_view,
                        is_host_pinned=self.is_host_pinned,
                        pinned_host_ptrs=pinned_ptrs,
                    )
                cur_off += lspec.page_size_bytes

    def close(self) -> None:
        """Drop all tensor views before unpinning host memory."""
        self.layers.clear()
        self._backing_u8 = None
        self.is_host_pinned = False
        for sub in reversed(self._pinned_ranges):
            try:
                unpin_tensor(sub)
            except RuntimeError as exc:
                logger.warning("Failed to unpin DDR host buffer range: %s", exc)
        self._pinned_ranges.clear()


def _build_matching_export_view(
    backing_u8: torch.Tensor,
    byte_offset: int,
    num_export_blocks: int,
    row_stride_bytes: int,
    spec: LayerLayoutSpec,
    gpu_tensor: torch.Tensor,
    *,
    token_major: bool = False,
) -> torch.Tensor:
    """Build a zero-copy CPU DRAM view matching `gpu_tensor` for NIXL registration."""
    elem_size = gpu_tensor.element_size()
    if byte_offset % elem_size == 0 and row_stride_bytes % elem_size == 0:
        typed_raw = torch.empty(0, dtype=gpu_tensor.dtype, device="cpu").set_(
            backing_u8.untyped_storage()
        )
        if gpu_tensor.ndim in (2, 3, 4):
            norm_t = gpu_tensor
            if (
                norm_t.ndim == 4
                and norm_t.shape[2] == spec.num_heads
                and 0 < norm_t.shape[1] <= spec.num_states
                and spec.num_states % norm_t.shape[1] == 0
                and (
                    norm_t.shape[1] != spec.num_heads
                    or (token_major and norm_t.stride(1) >= norm_t.stride(2))
                )
            ):
                norm_t = norm_t.transpose(1, 2)
            sub_shape = norm_t.shape[1:]
            sub_strides = norm_t.stride()[1:]
            max_span = (
                sum(
                    (dim - 1) * st for dim, st in zip(sub_shape, sub_strides) if dim > 0
                )
                + 1
            )
            if max_span * elem_size <= spec.page_size_bytes:
                return torch.as_strided(
                    typed_raw,
                    size=(num_export_blocks, *sub_shape),
                    stride=(row_stride_bytes // elem_size, *sub_strides),
                    storage_offset=byte_offset // elem_size,
                )
        elif gpu_tensor.ndim == 5 and spec.state_bytes % elem_size == 0:
            c_elem = spec.state_bytes // elem_size
            return torch.as_strided(
                typed_raw,
                size=(num_export_blocks, spec.num_heads, spec.num_states, c_elem),
                stride=(
                    row_stride_bytes // elem_size,
                    spec.num_states * c_elem,
                    c_elem,
                    1,
                ),
                storage_offset=byte_offset // elem_size,
            )
    return torch.as_strided(
        backing_u8,
        size=(num_export_blocks, spec.page_size_bytes),
        stride=(row_stride_bytes, 1),
        storage_offset=byte_offset,
    )
