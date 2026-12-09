# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Plan mixed sparse attention and recurrent state with native Ascend indexer pages."""

from collections import defaultdict
from collections.abc import Collection

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core import kv_cache_planning
from vllm.v1.hisparse.layout import get_hisparse_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import HiSparseHotSpec, HiSparseResidentSpec

    HISPARSE_PAGE_TYPES: tuple[type[KVCacheSpec], ...] = (HiSparseResidentSpec, HiSparseHotSpec)
else:
    from vllm.v1.kv_cache_interface import HiSparsePageSpec, KVCacheGroup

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


def get_hybrid_sfa_hisparse_groups(vllm_config: VllmConfig, layers):
    """Keep native indexer geometry and size recurrent groups against the device pool."""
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
    base_bytes = max(
        sum(spec.page_size_bytes for spec in get_group_layer_layouts(group).values())
        for group in sparse_groups
        if not group.host_resident
    )

    def make_groups(row_bytes: int):
        grouped_names = []
        for (page_bytes, _), names in recurrent_buckets.items():
            group_size = max(1, row_bytes // page_bytes)
            count = cdiv(len(names), group_size)
            grouped_names.extend(names[index::count] for index in range(count))
        if release:
            groups = kv_cache_planning.create_kv_cache_group_specs(specs, grouped_names)
        else:
            groups = [KVCacheGroup.from_layers({name: layers[name] for name in names}) for names in grouped_names]
        return sparse_groups + groups

    if vllm_config.cache_config.kv_cache_layout is None:
        return make_groups(base_bytes)

    # As in upstream #67262, consider whole recurrent pages and score them with
    # Core's device memory estimate. Only the recurrent grouping varies here.
    candidate_bytes = {base_bytes, kv_cache_planning._pool_bytes_per_block(vllm_config, sparse_groups)}
    candidate_bytes.update(
        page_bytes * count
        for (page_bytes, _), names in recurrent_buckets.items()
        for count in range(1, len(names) + 1)
        if page_bytes * count > base_bytes
    )
    builder = kv_cache_planning.DefaultKVCacheConfigBuilder()
    return min(
        (make_groups(row_bytes) for row_bytes in sorted(candidate_bytes)),
        key=lambda groups: kv_cache_planning._max_memory_usage_bytes_from_groups(builder, vllm_config, groups),
    )
