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
import pytest
import torch
from tensordict import TensorDict
from verl.utils.device import get_device_id, get_torch_device

from tests.utils.gpu_test_topology import enabled_gpu_count
from verl_omni.workers.engine.fsdp.diffusers_impl import PPODiffusersFSDPEngine
from verl_omni.workers.utils.pinned_staging import PinnedStagingPool

pytestmark = pytest.mark.skipif(not enabled_gpu_count() or torch.version.cuda is None, reason="requires a CUDA GPU")


def test_arena_cannot_be_overwritten_after_consumer_timeout():
    device = get_torch_device()
    stream = device.Stream()
    pool = PinnedStagingPool()
    done = device.Event()
    nbytes = 1024 * 1024

    def record_completion():
        done.record(stream)
        return done

    output = torch.empty(nbytes, dtype=torch.uint8, device=get_device_id())
    with pytest.raises(TimeoutError), pool.borrow(nbytes, nbytes, record_completion) as arena:
        arena.fill_(17)
        with device.stream(stream):
            device._sleep(600_000_000)
            output.copy_(arena, non_blocking=True)
        raise TimeoutError("consumer timed out")

    assert not done.query()
    with pool.borrow(nbytes, nbytes, record_completion) as busy:
        assert busy is None

    done.synchronize()
    with pool.borrow(nbytes, nbytes, record_completion) as reused:
        assert reused is arena
        reused.fill_(39)
    torch.testing.assert_close(output.cpu(), torch.full((nbytes,), 17, dtype=torch.uint8), rtol=0, atol=0)


@pytest.mark.parametrize("budget", [1, 1024 * 1024])
def test_actor_staging_matches_synchronous_with_or_without_pool_capacity(budget):
    engine = object.__new__(PPODiffusersFSDPEngine)
    engine._pinned_staging_pool = PinnedStagingPool()
    num_steps = 7
    chunk_size = 3
    micro_batch = TensorDict(
        {
            "timesteps": torch.arange(14).view(num_steps, 2).T,
            "latents": torch.arange(80).view(num_steps + 1, 2, 5).transpose(0, 1).to(torch.bfloat16),
            "scores": torch.arange(28).view(2, num_steps, 2).float(),
        },
        batch_size=[2],
    )
    fields = {"timesteps": 1, "latents": 2, "scores": 1}
    for _ in range(2):
        staged = [
            {key: value.clone() for key, value in step.items()}
            for step in engine._iter_prefetched_steps(micro_batch, fields, num_steps, chunk_size, budget)
        ]
        assert len(staged) == num_steps
        for index, step in enumerate(staged):
            for key, width in fields.items():
                torch.testing.assert_close(step[key].cpu(), micro_batch[key][:, index : index + width], rtol=0, atol=0)
