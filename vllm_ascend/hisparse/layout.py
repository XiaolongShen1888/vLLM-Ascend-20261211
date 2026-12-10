# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Plan mixed sparse attention and recurrent state with native Ascend indexer pages."""

import math
from collections import defaultdict
from collections.abc import Collection
from itertools import groupby

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core import kv_cache_planning
from vllm.v1.hisparse.layout import HISPARSE_HOT_SUFFIX, HISPARSE_RESIDENT_SUFFIX, get_hisparse_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.utils import vllm_version_is

_HISPARSE_PAGE_SUFFIXES = (HISPARSE_RESIDENT_SUFFIX, HISPARSE_HOT_SUFFIX)

if vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import HiSparseHotSpec, HiSparseResidentSpec, KVCacheGroupSpec

    HISPARSE_PAGE_TYPES: tuple[type[KVCacheSpec], ...] = (HiSparseResidentSpec, HiSparseHotSpec)
else:
    from vllm.v1.kv_cache_interface import HiSparsePageSpec, KVCacheGroup, KVCacheLayerConfig

    HISPARSE_PAGE_TYPES = (HiSparsePageSpec,)


def _is_native_indexer(spec: KVCacheSpec) -> bool:
    return isinstance(spec, AscendSFAIndexerCacheSpec) and spec.cache_role is SparseCacheRole.INDEXER


def _is_sparse_mla(spec: KVCacheSpec) -> bool:
    return isinstance(spec, MLAAttentionSpec) and spec.cache_role is SparseCacheRole.SPARSE


def has_hybrid_sfa_hisparse_specs(specs: Collection[KVCacheSpec]) -> bool:
    return (
        any(_is_native_indexer(spec) for spec in specs)
        and any(isinstance(spec, MambaSpec) for spec in specs)
        and any(_is_sparse_mla(spec) for spec in specs)
    )


def _get_hisparse_page_runs(source_group, page_layers) -> list[list[tuple[list[str], int]]]:
    """Keep each leader and its followers together, in runs of compatible pages."""
    source_specs = get_group_layer_layouts(source_group)
    units: list[list[str]] = []
    for name, spec in source_specs.items():
        if not units or spec.is_index_group_leader:
            units.append([])
        units[-1].append(name)

    def page_configs(unit: list[str]):
        return tuple(page_layers[unit[0] + suffix] for suffix in _HISPARSE_PAGE_SUFFIXES)

    return [
        [(unit, sum(source_specs[name].page_size_bytes for name in unit)) for unit in run]
        for _, run in groupby(units, key=page_configs)
    ]


def _repack_hisparse_page_groups(page_runs: list[list[tuple[list[str], int]]], page_layers, block_stride: int):
    """Pack both page roles with the same group boundaries."""
    partitions: list[list[str]] = []
    for run in page_runs:
        partitions.append([])
        used_bytes = 0
        for unit, unit_bytes in run:
            if used_bytes + unit_bytes > block_stride:
                partitions.append([])
                used_bytes = 0
            partitions[-1].extend(unit)
            used_bytes += unit_bytes

    groups = []
    release = vllm_version_is("0.34.0")
    for suffix in _HISPARSE_PAGE_SUFFIXES:
        for partition in partitions:
            layers = {name + suffix: page_layers[name + suffix] for name in partition}
            if release:
                page_spec = next(iter(layers.values()))
                groups.append(KVCacheGroupSpec(list(layers), page_spec, enable_kv_transfer=False))
            else:
                groups.append(KVCacheGroup.from_layers(layers, enable_kv_transfer=False))
    return groups


def get_hybrid_sfa_hisparse_groups(vllm_config: VllmConfig, layers):
    """Keep native indexer pages and pack recurrent, resident and hot groups in the device pool."""
    attention_config = getattr(vllm_config, "attention_config", None)
    if getattr(attention_config, "hisparse_config", None) is None:
        return None
    release = vllm_version_is("0.34.0")
    specs = layers if release else {name: layer.spec for name, layer in layers.items()}
    if not has_hybrid_sfa_hisparse_specs(specs.values()):
        return None
    # TODO: Support DSpark speculative decoding with HiSparse.
    if any(layer.is_draft for layer in layers.values()):
        raise ValueError("Ascend HiSparse with native SFA indexer and recurrent states does not support draft caches.")
    if (speculative_config := vllm_config.speculative_config) is not None and speculative_config.method not in (
        "ngram",
        "ngram_gpu",
    ):
        raise ValueError(
            "Ascend HiSparse with native SFA indexer and recurrent states only supports "
            f"ngram and ngram_gpu speculative decoding, got {speculative_config.method!r}."
        )

    sparse_layers = {}
    # A recurrent bucket has one page size and one layer config. On main the
    # config also includes the manager policy required to share a block table.
    recurrent_buckets = defaultdict(list)
    for name, spec in specs.items():
        if isinstance(spec, MambaSpec):
            recurrent_buckets[spec.page_size_bytes, layers[name]].append(name)
        elif _is_native_indexer(spec) or _is_sparse_mla(spec):
            sparse_layers[name] = layers[name]
        elif not isinstance(spec, HISPARSE_PAGE_TYPES):
            raise ValueError(f"Unsupported cache spec in Ascend hybrid SFA HiSparse: {name} ({type(spec).__name__}).")

    # The upstream layout uses regular groups to size the indexer manager block.
    # Keep them out of this call: Ascend's component-major indexer binds one
    # native kernel page per manager block and uses its own slot mapping.
    sparse_groups = get_hisparse_kv_cache_groups(vllm_config, sparse_layers)
    assert sparse_groups is not None

    def make_recurrent_groups(block_stride: int):
        grouped_names = []
        for (page_bytes, _), names in recurrent_buckets.items():
            group_size = max(1, block_stride // page_bytes)
            count = cdiv(len(names), group_size)
            grouped_names.extend(names[index::count] for index in range(count))
        if release:
            return kv_cache_planning.create_kv_cache_group_specs(specs, grouped_names)
        return [KVCacheGroup.from_layers({name: layers[name] for name in names}) for names in grouped_names]

    if vllm_config.cache_config.kv_cache_layout is None:
        base_bytes = max(
            sum(spec.page_size_bytes for spec in get_group_layer_layouts(group).values())
            for group in sparse_groups
            if not group.host_resident
        )
        return sparse_groups + make_recurrent_groups(base_bytes)

    source_group, indexer_group, *page_groups = sparse_groups
    page_specs = {name: spec for group in page_groups for name, spec in get_group_layer_layouts(group).items()}
    if release:
        page_layers = page_specs
    else:
        page_layers = {
            name: KVCacheLayerConfig(group.manager_config, page_specs[name])
            for group in page_groups
            for name in group.layer_names
        }
    page_runs = _get_hisparse_page_runs(source_group, page_layers)
    indexer_specs = get_group_layer_layouts(indexer_group).values()
    recurrent_specs = [specs[name] for names in recurrent_buckets.values() for name in names]
    # HiSparse uses a block-outermost layout. Its alignment is common to all groups.
    alignment = math.lcm(
        *(spec.get_block_stride_alignment() for spec in (*indexer_specs, *page_specs.values(), *recurrent_specs))
    )
    min_stride = round_up(
        max(
            sum(spec.page_size_bytes for spec in indexer_specs),
            max(unit_bytes for run in page_runs for _, unit_bytes in run),
            max(spec.page_size_bytes for spec in recurrent_specs),
        ),
        alignment,
    )
    candidate_strides = {min_stride}
    candidate_strides.update(
        round_up(page_bytes * count, alignment)
        for (page_bytes, _), names in recurrent_buckets.items()
        for count in range(1, len(names) + 1)
        if page_bytes * count > min_stride
    )
    # A new partition is possible only when another contiguous run of units fits.
    for run in page_runs:
        for start in range(len(run)):
            group_bytes = 0
            for _, unit_bytes in run[start:]:
                group_bytes += unit_bytes
                if group_bytes > min_stride:
                    candidate_strides.add(round_up(group_bytes, alignment))

    builder = kv_cache_planning.DefaultKVCacheConfigBuilder()
    # Core scores each full layout using its actual stride and allocation policies.
    return min(
        (
            [source_group, indexer_group]
            + _repack_hisparse_page_groups(page_runs, page_layers, stride)
            + make_recurrent_groups(stride)
            for stride in sorted(candidate_strides)
        ),
        key=lambda groups: kv_cache_planning._max_memory_usage_bytes_from_groups(builder, vllm_config, groups),
    )
