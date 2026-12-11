# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""DP engine admission for the adapters shared by routed MoE experts."""

import json
from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from torch.distributed import Store

_CAPACITY_KEY = "ascend_moe_lora/active"


class MoELoRAAdmission:
    """Reserve slots for DP-wide adapter IDs using the engine's existing store."""

    def __init__(self, store: "Store", max_loras: int) -> None:
        self.store = store
        self.max_loras = max_loras
        self.requests: dict[str, int] = {}

    def reserve(self, request_id: str, adapter_id: int) -> bool:
        current_id = self.requests.get(request_id)
        if current_id is not None:
            return current_id == adapter_id
        if not self._change_counts({str(adapter_id): 1}, acquiring=True):
            return False
        self.requests[request_id] = adapter_id
        return True

    def release(self, request_ids: set[str]) -> None:
        if not request_ids:
            return
        counts = Counter(str(self.requests[request_id]) for request_id in request_ids)
        self._change_counts({key: -count for key, count in counts.items()}, acquiring=False)
        for request_id in request_ids:
            del self.requests[request_id]

    def _change_counts(self, changes: Mapping[str, int], *, acquiring: bool) -> bool:
        state = self.store.compare_set(_CAPACITY_KEY, b"", b"[null,{}]")
        while True:
            _, counts = json.loads(state)
            if acquiring and len(counts) >= self.max_loras and not changes.keys() <= counts.keys():
                return False
            for key, delta in changes.items():
                remaining = counts.get(key, 0) + delta
                if remaining:
                    counts[key] = remaining
                else:
                    counts.pop(key, None)
            # TCPStore returns the current value on a failed CAS. Distinct
            # versions let concurrent identical count updates be distinguished.
            updated = json.dumps((uuid4().hex, counts), separators=(",", ":")).encode()
            state = self.store.compare_set(_CAPACITY_KEY, state, updated)
            if state == updated:
                return True
