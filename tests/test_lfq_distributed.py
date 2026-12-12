"""
Distributed correctness tests for the LFQ entropy regularizer.

Runs a 2-process gloo process group and checks that, even when the two ranks
hold different numbers of valid tokens:

1. every rank reports the same codebook / per-sample entropy as a
   single-process run over the combined tokens (token-weighted, never
   treating shards as equal observations);
2. after a data-parallel gradient reducer (all-reduce mean) the parameter
   gradients reproduce the single-process gradients to within 1e-5, for any
   shard sizes;
3. fixed-shape collectives complete when a rank has zero valid tokens
   (no NaN poisoning through a 0-token local mean).
"""

import os
import torch
import pytest
import torch.multiprocessing as mp
import torch.distributed as dist

from vector_quantize_pytorch import LFQ
from vector_quantize_pytorch.lookup_free_quantization import maybe_distributed_weighted_mean

# helpers

def make_quantizer(seed = 0, **kwargs):
    torch.manual_seed(seed)
    defaults = dict(
        dim = 8,
        codebook_size = 16,  # codebook_dim=4 -> in/out projections are trainable
        entropy_loss_weight = 0.25,
        diversity_gamma = 2.,
        commitment_loss_weight = 0.,
    )
    defaults.update(kwargs)
    quantizer = LFQ(**defaults)
    quantizer.train()
    return quantizer

def grads_of(module):
    return {
        name: param.grad.detach().clone()
        for name, param in module.named_parameters()
        if param.grad is not None
    }

def detach_breakdown(breakdown):
    return type(breakdown)(*(value.detach().clone() for value in breakdown))

def single_process_reference(x, mask = None, **kwargs):
    quantizer = make_quantizer(**kwargs)
    ret, breakdown = quantizer(
        x,
        return_loss_breakdown = True,
        mask = mask
    )
    ret.entropy_aux_loss.backward()
    return detach_breakdown(breakdown), grads_of(quantizer)

def setup_worker(rank, world_size, port):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group(backend = 'gloo', rank = rank, world_size = world_size)

def teardown_worker():
    dist.destroy_process_group()

# worker: arbitrary shards, optionally one rank with zero valid tokens

def entropy_worker(rank, world_size, port, x_full, shard_sizes, masks, ref, kwargs):
    setup_worker(rank, world_size, port)

    ref_breakdown, ref_grads = ref

    # split the same full batch into shards of the requested (possibly equal)
    # sizes, using disjoint slices of the combined batch
    boundaries = [0]
    for size in shard_sizes:
        boundaries.append(boundaries[-1] + size)
    start, end = boundaries[rank], boundaries[rank + 1]

    x = x_full[start:end]
    mask = None if masks is None else masks[rank]

    quantizer = make_quantizer(**kwargs)
    ret, breakdown = quantizer(x, return_loss_breakdown = True, mask = mask)

    # 1. both ranks must report the global, single-process entropy values
    assert torch.isfinite(breakdown.batch_entropy), rank
    assert torch.isfinite(breakdown.per_sample_entropy), rank

    assert torch.allclose(
        breakdown.batch_entropy, ref_breakdown.batch_entropy, atol = 1e-5, rtol = 1e-5
    ), (rank, breakdown.batch_entropy.item(), ref_breakdown.batch_entropy.item())

    assert torch.allclose(
        breakdown.per_sample_entropy, ref_breakdown.per_sample_entropy, atol = 1e-5, rtol = 1e-5
    ), (rank, breakdown.per_sample_entropy.item(), ref_breakdown.per_sample_entropy.item())

    assert torch.isfinite(ret.entropy_aux_loss)

    # 2. gradients: the differentiable weighted mean keeps the global 1 / N
    #    factor and adds a world-size factor in backward so that a data-parallel
    #    reducer (all-reduce mean over parameter gradients) reproduces the
    #    single-process gradient exactly, for any shard sizes. Simulate that
    #    reducer here by all-reducing the local parameter gradients
    ret.entropy_aux_loss.backward()
    local_grads = grads_of(quantizer)

    synced_grads = {}
    for name, grad in local_grads.items():
        reduced = grad.clone()
        dist.all_reduce(reduced)
        synced_grads[name] = reduced / world_size

    gathered = {}
    for name, grad in synced_grads.items():
        bucket = [torch.empty_like(grad) for _ in range(world_size)]
        dist.all_gather(bucket, grad)
        gathered[name] = bucket

    if rank == 0:
        for name, bucket in gathered.items():
            # after the reducer every rank holds the identical gradient
            for other in bucket[1:]:
                assert torch.allclose(other, bucket[0], atol = 1e-6), (name,)

            # that synchronized gradient matches the single-process gradient,
            # independent of how tokens were split across ranks
            assert torch.allclose(
                bucket[0], ref_grads[name], atol = 1e-5, rtol = 1e-5
            ), (name, (bucket[0] - ref_grads[name]).abs().max().item())

    teardown_worker()

# worker: fractional per-sample entropy, per-rank random subsampling

def frac_entropy_worker(rank, world_size, port, x_full):
    setup_worker(rank, world_size, port)

    shard_sizes = (4, 2)
    start = sum(shard_sizes[:rank])
    x = x_full[start:start + shard_sizes[rank]]

    quantizer = make_quantizer(frac_per_sample_entropy = 0.5)
    ret, breakdown = quantizer(x, return_loss_breakdown = True)

    # collectives must complete and every rank must agree on the global stats
    # (the per-rank random subsamples differ, so here we only check agreement)
    assert torch.isfinite(breakdown.batch_entropy)
    assert torch.isfinite(breakdown.per_sample_entropy)

    gathered_entropy = [torch.empty_like(breakdown.batch_entropy) for _ in range(world_size)]
    dist.all_gather(gathered_entropy, breakdown.batch_entropy)
    for other in gathered_entropy:
        assert torch.allclose(other, breakdown.batch_entropy, atol = 1e-6)

    gathered_per_sample = [torch.empty_like(breakdown.per_sample_entropy) for _ in range(world_size)]
    dist.all_gather(gathered_per_sample, breakdown.per_sample_entropy)
    for other in gathered_per_sample:
        assert torch.allclose(other, breakdown.per_sample_entropy, atol = 1e-6)

    teardown_worker()

# worker: direct checks of the weighted reduction, incl. empty shards

def weighted_mean_worker(rank, world_size, port):
    setup_worker(rank, world_size, port)

    local_value = torch.tensor([3.0, 6.0]) if rank == 0 else torch.tensor([1.0, 2.0])
    local_count = (3, 1)[rank]

    out = maybe_distributed_weighted_mean(local_value.clone(), local_count)
    # summed values [4, 8] over 4 total observations
    expected = torch.tensor([1.0, 2.0])
    assert torch.allclose(out, expected, atol = 1e-6), out

    # one rank contributes zero observations: its (zero) sum must not NaN out
    empty_value = local_value.clone() if rank == 0 else torch.zeros(2)
    empty_count = (3, 0)[rank]
    out_empty = maybe_distributed_weighted_mean(empty_value, empty_count)
    expected_empty = torch.tensor([1.0, 2.0])
    assert torch.allclose(out_empty, expected_empty, atol = 1e-6), out_empty

    # every rank empty: guarded division, no NaN, collective still completed
    out_all_empty = maybe_distributed_weighted_mean(torch.zeros(2), 0)
    assert torch.isfinite(out_all_empty).all()

    teardown_worker()

# tests

def test_lfq_weighted_mean_distributed(free_port):
    mp.spawn(weighted_mean_worker, args = (2, free_port), nprocs = 2, join = True)

@pytest.mark.parametrize('shard_sizes,masks', (
    # equal shards, no masking: classic balanced data parallel
    ((3, 3), None),
    # unequal shards, no masking
    ((4, 2), None),
    # rank 0 keeps 4 rows, rank 1 keeps none -> zero-token shard
    ((4, 2), (torch.tensor([True, True, True, True]), torch.tensor([False, False]))),
    # both ranks keep tokens, but different amounts
    ((4, 2), (torch.tensor([True, False, True, True]), torch.tensor([True, False]))),
))
def test_lfq_entropy_matches_single_process(free_port, shard_sizes, masks):
    torch.manual_seed(42)
    x_full = torch.randn(sum(shard_sizes), 3, 8)

    combined_mask = None
    if masks is not None:
        combined_mask = torch.cat(masks)

    ref = single_process_reference(x_full, mask = combined_mask)
    mp.spawn(
        entropy_worker,
        args = (2, free_port, x_full, shard_sizes, masks, ref, {}),
        nprocs = 2,
        join = True
    )

def test_lfq_frac_entropy_distributed_completes(free_port):
    torch.manual_seed(42)
    x_full = torch.randn(6, 3, 8)
    mp.spawn(frac_entropy_worker, args = (2, free_port, x_full), nprocs = 2, join = True)
