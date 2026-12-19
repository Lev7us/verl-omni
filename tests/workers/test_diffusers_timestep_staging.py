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
"""CUDA coverage for reuse of pinned and device timestep staging slots."""

from contextlib import closing

import pytest
import torch
from tensordict import TensorDict
from verl.utils.device import get_device_id, get_torch_device, is_cuda_available

from verl_omni.workers.engine.fsdp.diffusers_impl import PPODiffusersFSDPEngine

from ..utils.gpu_test_topology import enabled_gpu_count

pytestmark = pytest.mark.skipif(not is_cuda_available or not enabled_gpu_count(), reason="requires CUDA")


@pytest.mark.parametrize("chunk_size", [1, 2, 3])
@pytest.mark.parametrize("algorithm", ["ppo", "nft"])
def test_prefetched_steps_match_synchronous_steps(chunk_size, algorithm):
    engine = object.__new__(PPODiffusersFSDPEngine)
    batch_size, num_steps, features = 3, 10, 128
    rng = torch.Generator().manual_seed(7)
    values = torch.randn(batch_size, num_steps + 1, features, generator=rng)
    timesteps = torch.arange(num_steps).expand(batch_size, -1)
    prompts = torch.randn(batch_size, features, generator=rng)
    if algorithm == "ppo":
        tensors = {"all_latents": values, "all_timesteps": timesteps, "advantages": values[:, 1:, 0]}
        step_fields = {"all_latents": 2, "all_timesteps": 1, "advantages": 1}
    else:
        tensors = {"forward_noise": values[:, 1:], "train_timesteps": timesteps, "reward_prob": values[:, 1:, 0]}
        step_fields = {"forward_noise": 1, "train_timesteps": 1, "reward_prob": 1}
    batch = TensorDict({**tensors, "prompt_embeds": prompts}, batch_size=[batch_size])

    def run(prefetch):
        parameter = torch.ones(features, device=get_device_id(), requires_grad=True)
        copied_steps, storage_addresses = [], {key: set() for key in step_fields}
        for step in engine._iter_staged_steps(
            batch, step_fields, ["prompt_embeds"], num_steps, chunk_size, prefetch=prefetch
        ):
            copied_steps.append({key: step[key].clone() for key in step_fields})
            loss = step["prompt_embeds"].square().mean() * parameter.sum()
            for key in step_fields:
                value = step[key]
                storage_addresses[key].add(value.untyped_storage().data_ptr())
                loss = loss + (value.reshape(batch_size, -1, 1) * parameter).square().mean()
            loss.backward()
        return copied_steps, parameter.grad, storage_addresses

    torch_device = get_torch_device()
    stream = torch_device.Stream()
    with torch_device.stream(stream):
        expected_steps, expected_grad, _ = run(False)
        actual_steps, actual_grad, addresses = run(True)
    stream.synchronize()
    torch.testing.assert_close(actual_steps, expected_steps, rtol=0, atol=0)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    assert all(len(slots) == 2 for slots in addresses.values())


def test_prefetch_can_close_early_and_restart():
    engine = object.__new__(PPODiffusersFSDPEngine)
    values = torch.arange(8 * 1024 * 1024, dtype=torch.float32).reshape(1, 8, -1)
    batch = TensorDict({"latents": values}, batch_size=[1])
    with closing(engine._iter_prefetched_steps(batch, {"latents": 2}, num_steps=7, chunk_size=2)) as steps:
        first = next(steps)["latents"].clone()
        next(steps)  # Submit lookahead before closing the iterator.

    restart = TensorDict({"latents": -values}, batch_size=[1])
    for index, step in enumerate(engine._iter_prefetched_steps(restart, {"latents": 2}, 7, 2)):
        torch.testing.assert_close(step["latents"].cpu(), -values[:, index : index + 2], rtol=0, atol=0)
    torch.testing.assert_close(first.cpu(), values[:, :2], rtol=0, atol=0)
