import io

import pytest
import torch

from vector_quantize_pytorch import VectorQuantize


def make_vq(**kwargs):
    return VectorQuantize(
        dim = 8,
        codebook_size = 16,
        decay = 0.8,
        affine_param = True,
        **kwargs
    )


@pytest.fixture
def trained_vq():
    torch.manual_seed(0)
    vq = make_vq()
    vq.train()
    for _ in range(20):
        vq(torch.randn(4, 10, 8))
    vq.eval()
    return vq


def test_affine_stats_registered_upfront():
    vq = make_vq()
    cb = vq._codebook

    buffer_names = dict(cb.named_buffers())

    for name in (
        'batch_mean',
        'batch_variance',
        'codebook_mean',
        'codebook_variance',
        'batch_mean_needs_init',
        'batch_variance_needs_init',
        'codebook_mean_needs_init',
        'codebook_variance_needs_init',
    ):
        assert name in buffer_names

    # an unused quantizer has a complete, strict-loadable state dict
    fresh_state = make_vq().state_dict()
    reloaded = make_vq()
    missing, unexpected = reloaded.load_state_dict(fresh_state)
    assert missing == [] and unexpected == []


def test_training_updates_affine_stats_from_valid_observations():
    vq = make_vq()
    cb = vq._codebook

    assert bool(cb.batch_mean_needs_init) and bool(cb.codebook_mean_needs_init)

    vq.train()
    vq(torch.randn(4, 10, 8))

    assert not bool(cb.batch_mean_needs_init)
    assert not bool(cb.batch_variance_needs_init)
    assert not bool(cb.codebook_mean_needs_init)
    assert not bool(cb.codebook_variance_needs_init)

    batch_mean_before = cb.batch_mean.clone()
    codebook_mean_before = cb.codebook_mean.clone()

    vq(torch.randn(4, 10, 8))

    assert not torch.equal(batch_mean_before, cb.batch_mean)
    assert not torch.equal(codebook_mean_before, cb.codebook_mean)


def test_inference_does_not_mutate_affine_stats(trained_vq):
    cb = trained_vq._codebook

    snapshots = {
        name: getattr(cb, name).clone()
        for name in ('batch_mean', 'batch_variance', 'codebook_mean', 'codebook_variance')
    }

    trained_vq(torch.randn(8, 10, 8) * 50.)
    trained_vq(torch.randn(2, 10, 8) * 0.01)

    for name, snapshot in snapshots.items():
        assert torch.equal(snapshot, getattr(cb, name)), f'{name} changed during inference'


def test_inference_indices_independent_of_batch_and_prior_requests(trained_vq):
    target = torch.randn(1, 10, 8)
    reference_indices = trained_vq(target)[1]

    for scale in (0.1, 1., 10., 100.):
        companion = torch.randn(1, 10, 8) * scale
        batched = torch.cat([target, companion], dim = 0)
        indices = trained_vq(batched)[1][0]
        assert torch.equal(indices, reference_indices[0])

    for _ in range(5):
        trained_vq(torch.randn(8, 10, 8) * 25.)
        quantized, indices, _ = trained_vq(target)
        ref_quantized, reference_indices, _ = trained_vq(target)
        assert torch.equal(indices, reference_indices)
        assert torch.equal(quantized, ref_quantized)


def test_checkpoint_roundtrip_bit_exact(trained_vq):
    target = torch.randn(3, 10, 8)

    ref_quantized, ref_indices, _ = trained_vq(target)

    buffer = io.BytesIO()
    torch.save(trained_vq.state_dict(), buffer)
    buffer.seek(0)

    loaded = make_vq()
    missing, unexpected = loaded.load_state_dict(torch.load(buffer, weights_only = True))
    assert missing == [] and unexpected == []
    loaded.eval()

    loaded_quantized, loaded_indices, _ = loaded(target)

    assert torch.equal(loaded_indices, ref_indices)
    assert torch.equal(loaded_quantized, ref_quantized)

    # the reloaded instance must also stay frozen during inference
    for _ in range(5):
        loaded(torch.randn(8, 10, 8) * 100.)

    requantized, reindices, _ = loaded(target)
    assert torch.equal(reindices, ref_indices)
    assert torch.equal(requantized, ref_quantized)


def test_loaded_checkpoint_can_resume_training(trained_vq):
    buffer = io.BytesIO()
    torch.save(trained_vq.state_dict(), buffer)
    buffer.seek(0)

    loaded = make_vq()
    loaded.load_state_dict(torch.load(buffer, weights_only = True))
    loaded.train()

    before = loaded._codebook.batch_mean.clone()
    loaded(torch.randn(4, 10, 8))

    assert not torch.equal(before, loaded._codebook.batch_mean)


def test_fresh_instance_eval_skips_affine_transform():
    # first-use semantics: with no trained stats, affine normalization is a no-op
    # and inference is still deterministic
    vq = make_vq()
    vq.eval()

    plain = VectorQuantize(dim = 8, codebook_size = 16, decay = 0.8)
    plain.eval()
    plain._codebook.embed.copy_(vq._codebook.embed)

    target = torch.randn(2, 5, 8)

    quantized, indices, _ = vq(target)
    plain_quantized, plain_indices, _ = plain(target)

    assert torch.equal(indices, plain_indices)
    assert torch.equal(quantized, plain_quantized)
    assert bool(vq._codebook.batch_mean_needs_init)

    # batched companions must not change anything, nor lazily initialize stats
    batched = torch.cat([target, torch.randn(6, 5, 8) * 30.])
    batched_indices = vq(batched)[1][:2]
    assert torch.equal(batched_indices, indices)
    assert bool(vq._codebook.batch_mean_needs_init)


def test_old_format_checkpoint_with_trained_stats_loads(trained_vq):
    # checkpoints saved by the previous implementation did not persist
    # batch stats' needs-init flags
    old_state = dict(trained_vq.state_dict())
    del old_state['_codebook.batch_mean_needs_init']
    del old_state['_codebook.batch_variance_needs_init']

    loaded = make_vq()
    missing, unexpected = loaded.load_state_dict(old_state)
    assert missing == [] and unexpected == []
    assert not bool(loaded._codebook.batch_mean_needs_init)

    target = torch.randn(3, 10, 8)
    loaded.eval()
    ref_quantized, ref_indices, _ = trained_vq(target)
    loaded_quantized, loaded_indices, _ = loaded(target)

    assert torch.equal(loaded_indices, ref_indices)
    assert torch.equal(loaded_quantized, ref_quantized)


def test_old_format_checkpoint_without_batch_stats_loads():
    # an older checkpoint from a quantizer that never processed a batch
    # had no batch stat buffers at all
    fresh_state = make_vq().state_dict()
    old_state = {
        key: value
        for key, value in fresh_state.items()
        if not key.startswith(('_codebook.batch_mean', '_codebook.batch_variance'))
    }

    loaded = make_vq()
    missing, unexpected = loaded.load_state_dict(old_state)
    assert missing == [] and unexpected == []

    assert bool(loaded._codebook.batch_mean_needs_init)
    assert bool(loaded._codebook.batch_variance_needs_init)

    # inference must keep the uninitialized meaning
    loaded.eval()
    loaded(torch.randn(2, 5, 8))
    assert bool(loaded._codebook.batch_mean_needs_init)


def test_masked_training_initializes_affine_stats():
    vq = make_vq()
    vq.train()

    mask = torch.ones(3, 7, dtype = torch.bool)
    mask[0, 4:] = False
    vq(torch.randn(3, 7, 8), mask = mask)

    assert not bool(vq._codebook.batch_mean_needs_init)
    assert not bool(vq._codebook.codebook_mean_needs_init)
