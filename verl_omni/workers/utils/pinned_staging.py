# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Lease pinned host staging memory across CUDA transfers."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Protocol

import torch


class _Completion(Protocol):
    def query(self) -> bool: ...


class PinnedStagingPool:
    """Own one reusable pinned arena and defer its reuse until the copy stream has drained."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._buffer: torch.Tensor | None = None
        self._completion: _Completion | None = None
        self._in_use = False

    @contextmanager
    def borrow(
        self, nbytes: int, limit: int, record_completion: Callable[[], _Completion | None]
    ) -> Iterator[torch.Tensor | None]:
        """Yield an arena or None on exhaustion. Record a completion fence unless already drained."""
        # Match the pinned allocator's size classes so the limit also covers arena rounding.
        capacity = 1 << (max(1, nbytes) - 1).bit_length()
        buffer = None
        with self._lock:
            if not self._in_use and (self._completion is None or self._completion.query()):
                self._completion = None
                if self._buffer is not None and self._buffer.numel() > limit:
                    self._buffer = None
                if capacity <= limit:
                    if self._buffer is None or self._buffer.numel() < capacity:
                        self._buffer = None
                        self._buffer = torch.empty(capacity, dtype=torch.uint8, device="cpu", pin_memory=True)
                    buffer = self._buffer
                    self._in_use = True
        try:
            yield buffer
        finally:
            if buffer is not None:
                # If recording fails, keep the arena quarantined for this pool's lifetime.
                completion = record_completion()
                with self._lock:
                    self._completion = completion
                    self._in_use = False
