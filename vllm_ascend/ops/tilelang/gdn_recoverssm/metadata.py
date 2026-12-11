# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Integer metadata staging and align bookkeeping for synchronous recovery."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher, make_tilelang_warmup_tensor

from ._jit import _GDNTileLangJitKernel, device_index_for, dtype_name, flatten_strided, torch_dtype_from_name

METADATA_THREADS = 256
METADATA_BLOCK_CAP = 64


def _flat(tensor: torch.Tensor) -> torch.Tensor:
    """Keep storage offsets and positive-stride layouts without copying data."""
    if any(stride < 0 for stride in tensor.stride()):
        raise ValueError("Recovery metadata does not support negative strides")
    return flatten_strided(tensor)


def _key(tensors: tuple[torch.Tensor, ...]) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]:
    # Extents and values are runtime inputs. In particular, changing the live
    # batch or graph bucket must not trigger a compilation miss.
    return tuple(dtype_name(t.dtype) for t in tensors), tuple(tuple(t.stride()) for t in tensors)


@dataclass(frozen=True)
class StageMetadataKey:
    dtypes: tuple[str, ...]
    strides: tuple[tuple[int, ...], ...]
    capacity: int
    width: int
    mapped: bool
    align: bool
    copy_accepted: bool


@dataclass(frozen=True)
class AlignMetadataKey:
    dtypes: tuple[str, ...]
    strides: tuple[tuple[int, ...], ...]
    block_size: int
    width: int
    mapped: bool


def _build_stage(key: StageMetadataKey, *, jit: bool) -> Any:
    import tilelang
    import tilelang.ascend.language as T

    dtypes = key.dtypes
    strides = key.strides
    capacity = key.capacity
    width = key.width
    mapped = key.mapped
    align = key.align
    copy_accepted = key.copy_accepted
    na, ni, no, nm, nt, nc, noi, noo, nom = T.dynamic("na ni no nm nt nc noi noo nom")
    blocks = METADATA_BLOCK_CAP

    decorator = (
        tilelang.jit(
            target="ascend",
            execution_backend="tvm_ffi",
        )
        if jit
        else T.prim_func
    )

    @decorator
    def gdn_recoverssm_stage_metadata(
        accepted: T.Tensor((na,), dtypes[0]),
        indices: T.Tensor((ni,), dtypes[1]),
        offsets: T.Tensor((no,), dtypes[2]),
        mapping: T.Tensor((nm,), dtypes[3]),
        table: T.Tensor((nt,), dtypes[4]),
        computed: T.Tensor((nc,), dtypes[5]),
        out_accepted: T.Tensor((capacity,), dtypes[6]),
        out_indices: T.Tensor((noi,), dtypes[7]),
        out_offsets: T.Tensor((noo,), dtypes[8]),
        out_mapping: T.Tensor((nom,), dtypes[9]),
        out_table: T.Tensor((capacity * width if align else capacity,), dtypes[10]),
        out_computed: T.Tensor((capacity,), dtypes[11]),
        batch: T.int32,
        sampled_rows: T.int32,
        bucket: T.int32,
    ):
        count = T.max(capacity * width if align else capacity, bucket + 1)
        with T.Kernel(blocks) as block:  # noqa: SIM117 - nested TileLang launch and thread domains
            with T.SimtVF(threads=METADATA_THREADS):
                for wave in T.serial((count + blocks * METADATA_THREADS - 1) // (blocks * METADATA_THREADS)):
                    i = (wave * blocks + block) * METADATA_THREADS + T.get_thread_binding(0)
                    if copy_accepted and i < capacity:
                        value = T.alloc_var(dtypes[6], init=0)
                        if i < sampled_rows:
                            value = T.cast(accepted[i * strides[0][0]], dtypes[6])
                        out_accepted[i] = value
                    if i < bucket:
                        page = T.alloc_var(dtypes[7], init=0)
                        row = T.alloc_var(dtypes[9], init=0)
                        if i < batch:
                            page = T.cast(indices[i * strides[1][0]], dtypes[7])
                            if mapped:
                                row = T.cast(mapping[i * strides[3][0]], dtypes[9])
                            else:
                                row = T.cast(i, dtypes[9])
                        out_indices[i] = page
                        out_mapping[i] = row
                    if i < bucket + 1:
                        out_offsets[i] = T.cast(offsets[T.min(i, batch) * strides[2][0]], dtypes[8])
                    if align:
                        if i < capacity:
                            tokens = T.alloc_var(dtypes[11], init=0)
                            if i < sampled_rows:
                                tokens = T.cast(computed[i * strides[5][0]], dtypes[11])
                            out_computed[i] = tokens
                        if i < capacity * width:
                            row = i // width
                            column = i % width
                            page = T.alloc_var(dtypes[10], init=0)
                            if row < sampled_rows:
                                page = T.cast(table[row * strides[4][0] + column * strides[4][1]], dtypes[10])
                            out_table[i] = page

    return gdn_recoverssm_stage_metadata


def _build_align(key: AlignMetadataKey, *, jit: bool) -> Any:
    import tilelang
    import tilelang.ascend.language as T

    dtypes = key.dtypes
    strides = key.strides
    block_size = key.block_size
    width = key.width
    mapped = key.mapped
    ni, na, nm, nc, ns, no = T.dynamic("ni na nm nc ns no")

    decorator = (
        tilelang.jit(
            target="ascend",
            execution_backend="tvm_ffi",
        )
        if jit
        else T.prim_func
    )

    @decorator
    def gdn_recoverssm_align_metadata(
        idx_mapping: T.Tensor((ni,), dtypes[0]),
        accepted: T.Tensor((na,), dtypes[1]),
        mapping: T.Tensor((nm,), dtypes[2]),
        computed: T.Tensor((nc,), dtypes[3]),
        state_indices: T.Tensor((ns,), dtypes[4]),
        num_accepted: T.Tensor((no,), dtypes[5]),
        count: T.int32,
    ):
        with T.Kernel(METADATA_BLOCK_CAP) as block:  # noqa: SIM117 - nested TileLang launch and thread domains
            with T.SimtVF(threads=METADATA_THREADS):
                for wave in T.serial(
                    (count + METADATA_BLOCK_CAP * METADATA_THREADS - 1) // (METADATA_BLOCK_CAP * METADATA_THREADS)
                ):
                    row = (wave * METADATA_BLOCK_CAP + block) * METADATA_THREADS + T.get_thread_binding(0)
                    if row < count:
                        request = T.alloc_var("int64", init=T.cast(row, "int64"))
                        if mapped:
                            request = T.cast(mapping[row * strides[2][0]], "int64")
                        slot = T.cast(idx_mapping[request * strides[0][0]], "int64")
                        if slot >= 0:
                            end = computed[request * strides[3][0]] + accepted[request * strides[1][0]] - 1
                            state_indices[slot * strides[4][0]] = T.cast(
                                T.min(T.max(end, 0) // block_size, width - 1), dtypes[4]
                            )
                            num_accepted[slot * strides[5][0]] = T.cast(1, dtypes[5])

    return gdn_recoverssm_align_metadata


def stage_kernel(
    dtypes: tuple[str, ...],
    strides: tuple[tuple[int, ...], ...],
    capacity: int,
    width: int,
    mapped: bool,
    align: bool,
    copy_accepted: bool,
) -> Any:
    return _build_stage(StageMetadataKey(dtypes, strides, capacity, width, mapped, align, copy_accepted), jit=False)


def align_kernel(
    dtypes: tuple[str, ...],
    strides: tuple[tuple[int, ...], ...],
    block_size: int,
    width: int,
    mapped: bool,
) -> Any:
    return _build_align(AlignMetadataKey(dtypes, strides, block_size, width, mapped), jit=False)


class StageMetadataJitKernel(_GDNTileLangJitKernel[StageMetadataKey]):
    """AscendTileLangJitKernel wrapper for synchronous commit metadata staging."""

    def _build_jit(self, compile_key: StageMetadataKey) -> Any:
        return _build_stage(compile_key, jit=True)

    def warmup_inputs(self, compile_key: StageMetadataKey) -> dict[str, Any]:
        cap = compile_key.capacity
        sizes = (16, 16, 16, 16, 16, 16, cap, 16, 17, 16, cap * compile_key.width if compile_key.align else cap, cap)
        tensors = tuple(
            make_tilelang_warmup_tensor(torch_dtype_from_name(dt), sz)
            for dt, sz in zip(compile_key.dtypes, sizes, strict=True)
        )
        return {"compile_key": compile_key, "tensors": tensors, "batch": 1, "sampled_rows": 1, "bucket": 1}

    @kernel_launcher
    def __call__(
        self, compile_key: StageMetadataKey, tensors: tuple[Any, ...], batch: int, sampled_rows: int, bucket: int
    ) -> tuple[tuple[StageMetadataKey], tuple[Any, ...]]:
        return (compile_key,), (*tensors, batch, sampled_rows, bucket)


class AlignMetadataJitKernel(_GDNTileLangJitKernel[AlignMetadataKey]):
    """AscendTileLangJitKernel wrapper for align mode post-commit bookkeeping."""

    def _build_jit(self, compile_key: AlignMetadataKey) -> Any:
        return _build_align(compile_key, jit=True)

    def warmup_inputs(self, compile_key: AlignMetadataKey) -> dict[str, Any]:
        tensors = tuple(make_tilelang_warmup_tensor(torch_dtype_from_name(dt), 16) for dt in compile_key.dtypes)
        return {"compile_key": compile_key, "tensors": tensors, "count": 1}

    @kernel_launcher
    def __call__(
        self, compile_key: AlignMetadataKey, tensors: tuple[Any, ...], count: int
    ) -> tuple[tuple[AlignMetadataKey], tuple[Any, ...]]:
        return (compile_key,), (*tensors, count)


class GDNRecoverSSMMetadataKernels:
    """Per-worker owner for metadata staging and align bookkeeping TileLang kernels."""

    def __init__(self) -> None:
        self.stage_kernel = StageMetadataJitKernel()
        self.align_kernel = AlignMetadataJitKernel()

    def stage_commit_metadata(
        self,
        accepted: torch.Tensor,
        indices: torch.Tensor,
        offsets: torch.Tensor,
        mapping: torch.Tensor | None,
        table: torch.Tensor | None,
        computed: torch.Tensor | None,
        out_accepted: torch.Tensor,
        out_indices: torch.Tensor,
        out_offsets: torch.Tensor,
        out_mapping: torch.Tensor,
        out_table: torch.Tensor | None,
        out_computed: torch.Tensor | None,
        *,
        copy_accepted: bool = True,
    ) -> None:
        """Copy one group's metadata into contiguous graph-stable output buffers."""
        batch, bucket, capacity = indices.numel(), out_indices.numel(), out_accepted.numel()
        if indices.ndim != 1 or offsets.shape != (batch + 1,) or batch > bucket:
            raise ValueError("Staging request metadata does not fit the output bucket")
        if accepted.ndim != 1 or not accepted.numel() or accepted.numel() > capacity:
            raise ValueError("Staging sampler counts must be nonempty and fit capacity")
        if out_offsets.shape != (bucket + 1,) or out_mapping.shape != (bucket,):
            raise ValueError("Staging output offsets and mapping must match the bucket")
        if mapping is None and accepted.numel() < batch:
            raise ValueError("Staging sampler counts do not cover the requests")
        if mapping is not None and (mapping.ndim != 1 or mapping.numel() < batch):
            raise ValueError("Staging request mapping does not cover the requests")
        align = table is not None
        if align:
            if table.ndim != 2:
                raise ValueError("Align staging requires a two-dimensional table")
            width = table.shape[1]
            if computed is None or out_table is None or out_computed is None:
                raise ValueError("Align staging requires input and output tables and computed lengths")
            if (
                width < 1
                or table.shape[0] < accepted.numel()
                or computed.ndim != 1
                or computed.numel() < accepted.numel()
                or out_table.shape != (capacity, width)
                or out_computed.shape != (capacity,)
            ):
                raise ValueError("Align staging metadata must cover the sampler rows and output capacity")
        else:
            width = 1
        tensors = (
            accepted,
            indices,
            offsets,
            mapping if mapping is not None else accepted,
            table if table is not None else accepted,
            computed if align and computed is not None else accepted,
            out_accepted,
            out_indices,
            out_offsets,
            out_mapping,
            out_table if align and out_table is not None else out_accepted,
            out_computed if align and out_computed is not None else out_accepted,
        )
        if any(t.dtype not in (torch.int32, torch.int64) or t.device != accepted.device for t in tensors):
            raise ValueError("Recovery metadata must be INT32/INT64 on one device")
        if any(not t.is_contiguous() for t in tensors[6:]):
            raise ValueError("Staging outputs must be contiguous")
        dtypes, strides = _key(tensors)
        stage_key = StageMetadataKey(dtypes, strides, capacity, width, mapping is not None, align, copy_accepted)
        self.stage_kernel(stage_key, tuple(_flat(t) for t in tensors), batch, accepted.numel(), bucket)

    def postprocess_align(
        self,
        idx_mapping: torch.Tensor,
        accepted: torch.Tensor,
        mapping: torch.Tensor | None,
        computed: torch.Tensor,
        state_indices: torch.Tensor,
        num_accepted: torch.Tensor,
        *,
        count: int,
        block_size: int,
        width: int,
    ) -> None:
        """Update running columns and reset copy bias after committing accepted state."""
        if not count:
            return
        if block_size < 1 or width < 1:
            raise ValueError("Align bookkeeping requires a positive block size and table width")
        tensors = (idx_mapping, accepted, mapping if mapping is not None else accepted, computed, state_indices, num_accepted)
        if any(t.dtype not in (torch.int32, torch.int64) or t.device != accepted.device for t in tensors):
            raise ValueError("Align metadata must be INT32/INT64 on one device")
        dtypes, strides = _key(tensors)
        align_key = AlignMetadataKey(dtypes, strides, block_size, width, mapping is not None)
        self.align_kernel(align_key, tuple(_flat(t) for t in tensors), count)

    def warmup_align_metadata(
        self,
        computed: torch.Tensor,
        state_indices: torch.Tensor,
        num_accepted: torch.Tensor,
        *,
        block_size: int,
        width: int,
    ) -> None:
        """Compile both request-mapping modes without allocating or running a kernel."""
        dtypes = ("int64", "int32", "int32", dtype_name(computed.dtype), dtype_name(state_indices.dtype), dtype_name(num_accepted.dtype))
        strides = ((1,), (1,), (1,), tuple(computed.stride()), tuple(state_indices.stride()), tuple(num_accepted.stride()))
        for mapped in (False, True):
            self.align_kernel.compile(AlignMetadataKey(dtypes, strides, block_size, width, mapped))

    def register_warmup(
        self,
        *,
        capacity: int,
        align: bool,
        block_table_widths: Sequence[int] = (),
        block_sizes: Sequence[int] = (),
        table_strides: Sequence[tuple[int, int]] = (),
        computed_dtype: torch.dtype = torch.int32,
        computed_stride: tuple[int, ...] = (1,),
        state_indices_dtype: torch.dtype = torch.int32,
        state_indices_stride: tuple[int, ...] = (1,),
        num_accepted_dtype: torch.dtype = torch.int32,
        num_accepted_stride: tuple[int, ...] = (1,),
    ) -> None:
        """Register all reachable Stage and Align compile keys with JitWarmupRegistry."""
        stage_keys: list[StageMetadataKey] = []
        align_keys: list[AlignMetadataKey] = []
        if align:
            t_strides = list(table_strides) if table_strides else [(w, 1) for w in block_table_widths]
            comp_dt, st_dt, na_dt = dtype_name(computed_dtype), dtype_name(state_indices_dtype), dtype_name(num_accepted_dtype)
            for width, block_size, t_stride in zip(block_table_widths, block_sizes, t_strides, strict=True):
                stage_dtypes = ("int32",) * 5 + (comp_dt,) + ("int32",) * 5 + (comp_dt,)
                stage_strides = ((1,),) * 4 + (tuple(t_stride), tuple(computed_stride)) + ((1,),) * 4 + ((width, 1), (1,))
                stage_keys.extend(
                    StageMetadataKey(stage_dtypes, stage_strides, capacity, width, mapped, True, copy_acc)
                    for mapped in (False, True)
                    for copy_acc in (False, True)
                )
                align_dtypes = ("int64", "int32", "int32", comp_dt, st_dt, na_dt)
                align_strides = ((1,), (1,), (1,), tuple(computed_stride), tuple(state_indices_stride), tuple(num_accepted_stride))
                align_keys.extend(
                    AlignMetadataKey(align_dtypes, align_strides, block_size, width, mapped) for mapped in (False, True)
                )
        else:
            stage_keys.extend(
                StageMetadataKey(("int32",) * 12, ((1,),) * 12, capacity, 1, mapped, False, copy_acc)
                for mapped in (False, True)
                for copy_acc in (False, True)
            )
        if stage_keys:
            self.stage_kernel.register_warmup(stage_keys)
        if align_keys:
            self.align_kernel.register_warmup(align_keys)


@lru_cache(maxsize=16)
def _default_metadata_kernels(device_index: int) -> GDNRecoverSSMMetadataKernels:
    del device_index
    return GDNRecoverSSMMetadataKernels()


def stage_commit_metadata(
    accepted: torch.Tensor, *args: Any, kernels: GDNRecoverSSMMetadataKernels | None = None, **kwargs: Any
) -> None:
    owner = kernels if kernels is not None else _default_metadata_kernels(device_index_for(accepted))
    owner.stage_commit_metadata(accepted, *args, **kwargs)


def postprocess_align(
    idx_mapping: torch.Tensor,
    accepted: torch.Tensor,
    *args: Any,
    kernels: GDNRecoverSSMMetadataKernels | None = None,
    **kwargs: Any,
) -> None:
    owner = kernels if kernels is not None else _default_metadata_kernels(device_index_for(accepted))
    owner.postprocess_align(idx_mapping, accepted, *args, **kwargs)


def warmup_align_metadata(
    computed: torch.Tensor, *args: Any, kernels: GDNRecoverSSMMetadataKernels | None = None, **kwargs: Any
) -> None:
    owner = kernels if kernels is not None else _default_metadata_kernels(device_index_for(computed))
    owner.warmup_align_metadata(computed, *args, **kwargs)
