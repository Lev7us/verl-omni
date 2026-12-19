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
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

import pytest
import torch

from verl_omni.workers.utils.pinned_staging import PinnedStagingPool


@pytest.fixture
def host_alloc():
    empty = torch.empty

    def pageable_empty(*args, pin_memory, **kwargs):
        assert pin_memory
        return empty(*args, **kwargs)

    with patch("verl_omni.workers.utils.pinned_staging.torch.empty", side_effect=pageable_empty) as alloc:
        yield alloc


def test_pool_bounds_arena_and_reuses_smaller_requests(host_alloc):
    pool = PinnedStagingPool()
    completion = Mock()
    completion.query.return_value = True
    with pool.borrow(65, 100, lambda: completion) as buffer:
        assert buffer is None
    host_alloc.assert_not_called()

    with pool.borrow(65, 128, lambda: completion) as buffer:
        assert buffer.numel() == 128
    with pool.borrow(40, 128, lambda: completion) as reused:
        assert reused is buffer
    with pool.borrow(40, 64, lambda: completion) as resized:
        assert resized.numel() == 64
    assert host_alloc.call_count == 2


def test_pool_quarantines_cancelled_copy_until_completion(host_alloc):
    pool = PinnedStagingPool()
    finished = Event()
    completion = Mock(query=finished.is_set)

    def available():
        with pool.borrow(64, 64, lambda: completion) as buffer:
            return buffer

    with ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(TimeoutError, match="consumer timed out"):
            with pool.borrow(64, 64, lambda: completion) as first:
                assert executor.submit(available).result(timeout=5) is None
                raise TimeoutError("consumer timed out")
        assert executor.submit(available).result(timeout=5) is None
        finished.set()
        assert executor.submit(available).result(timeout=5) is first
    host_alloc.assert_called_once()


def test_pool_keeps_arena_if_completion_cannot_be_recorded(host_alloc):
    pool = PinnedStagingPool()
    record = Mock(side_effect=RuntimeError("event record failed"))
    with pytest.raises(RuntimeError, match="event record failed"), pool.borrow(64, 128, record) as buffer:
        assert buffer is not None
    with pool.borrow(128, 128, record) as buffer:
        assert buffer is None
    record.assert_called_once()
    host_alloc.assert_called_once()
