import copy

import pytest

param = pytest.mark.parametrize

import torch

from vector_quantize_pytorch import VectorQuantize, ResidualVQ


# fixed setup: every batch has the same number of valid tokens, followed by padding

BATCH = 2
VALID = 5
LENGTH = 8
DIM = 16

TOL = 1e-6


def make_batch(padding_scale = 3.):
    generator = torch.Generator().manual_seed(0)

    valid = torch.randn(BATCH, VALID, DIM, generator = generator)
    padding = torch.randn(BATCH, LENGTH - VALID, DIM, generator = generator) * padding_scale

    x = torch.cat((valid, padding), dim = 1)

    mask = torch.zeros(BATCH, LENGTH, dtype = torch.bool)
    mask[:, :VALID] = True

    return x, mask


def fresh(module):
    return copy.deepcopy(module)


def split_output(out, channel_first):
    quantized, indices, loss = out[0], out[1], out[2]

    if channel_first:
        quantized = quantized.transpose(1, 2)

    return quantized, indices, loss


def total_loss(loss):
    return loss.sum() if loss.ndim else loss


def valid_grad(grad, channel_first):
    # the leaf input created in `run_forward` follows the quantizer's expected layout
    # channel first inputs are (batch, dim, seq), everything else is (batch, seq, dim)

    if channel_first:
        grad = grad.transpose(1, 2)
    return grad[:, :VALID]


def padding_grad(grad, channel_first):
    if channel_first:
        grad = grad.transpose(1, 2)
    return grad[:, VALID:]


def run_forward(module, x, mask, channel_first, forward_kwargs = dict(), use_mask = True):
    if channel_first:
        x = x.transpose(1, 2)

    x = x.detach().clone().requires_grad_(True)

    out = module(x, mask = mask if use_mask else None, **forward_kwargs)

    quantized, indices, loss = split_output(out, channel_first)

    return x, quantized, indices, loss


def assert_masked_matches_unpadded(
    make_quantizer,
    forward_kwargs = dict(),
    channel_first = False,
    check_loss_padding_grads = True,
    expected_padding = 'zeros'
):
    x, mask = make_batch()

    torch.manual_seed(42)
    padded = make_quantizer()
    unpadded = fresh(padded)

    padded.train()
    unpadded.train()

    # the two forwards get the same random state, so that any random draws made while
    # quantizing the valid tokens line up (e.g. k-means init, stochastic code sampling)

    rng_state = torch.get_rng_state()

    padded_input, padded_quantized, padded_indices, padded_loss = run_forward(padded, x.clone().requires_grad_(True), mask, channel_first, forward_kwargs)

    torch.set_rng_state(rng_state)

    unpadded_input, unpadded_quantized, unpadded_indices, unpadded_loss = run_forward(unpadded, x[:, :VALID].clone().requires_grad_(True), mask, channel_first, forward_kwargs, use_mask = False)

    # total loss must match the computation on the same valid tokens without padding

    assert torch.allclose(total_loss(padded_loss), total_loss(unpadded_loss), atol = TOL)

    # quantized values and indices for the valid tokens must match

    assert torch.allclose(padded_quantized[:, :VALID], unpadded_quantized.reshape(BATCH, VALID, *unpadded_quantized.shape[2:]), atol = TOL)
    assert torch.equal(padded_indices[:, :VALID], unpadded_indices.reshape(BATCH, VALID, *unpadded_indices.shape[2:]))

    # non-observable padding

    assert (padded_indices[:, VALID:] == -1).all()

    if expected_padding == 'zeros':
        assert (padded_quantized[:, VALID:] == 0.).all()

    # input gradients

    total_loss(padded_loss).backward()
    total_loss(unpadded_loss).backward()

    assert padded_input.grad is not None
    assert unpadded_input.grad is not None

    assert torch.allclose(valid_grad(padded_input.grad, channel_first), valid_grad(unpadded_input.grad, channel_first), atol = TOL)

    if check_loss_padding_grads:
        assert (padding_grad(padded_input.grad, channel_first) == 0.).all()

    # codebook statistics must be identical - only valid tokens contribute

    padded_codebooks = [layer._codebook for layer in padded.layers] if hasattr(padded, 'layers') else [padded._codebook]
    unpadded_codebooks = [layer._codebook for layer in unpadded.layers] if hasattr(unpadded, 'layers') else [unpadded._codebook]

    for stats_a, stats_b in zip(padded_codebooks, unpadded_codebooks):
        assert torch.allclose(stats_a.cluster_size, stats_b.cluster_size, atol = TOL)
        assert torch.allclose(stats_a.embed_avg, stats_b.embed_avg, atol = TOL)
        assert torch.allclose(stats_a.embed, stats_b.embed, atol = TOL)


def assert_padding_value_independent(
    make_quantizer,
    forward_kwargs = dict(),
    channel_first = False,
    check_padding_grads = True
):
    x, mask = make_batch()

    # same valid tokens, completely different padding values

    other_x, _ = make_batch(padding_scale = -13.)
    other_x[:, :VALID] = x[:, :VALID]

    torch.manual_seed(42)
    module_a = make_quantizer()
    module_b = fresh(module_a)

    module_a.train()
    module_b.train()

    rng_state = torch.get_rng_state()

    input_a, quantized_a, indices_a, loss_a = run_forward(module_a, x.clone().requires_grad_(True), mask, channel_first, forward_kwargs)

    torch.set_rng_state(rng_state)

    input_b, quantized_b, indices_b, loss_b = run_forward(module_b, other_x.clone().requires_grad_(True), mask, channel_first, forward_kwargs)

    assert torch.allclose(total_loss(loss_a), total_loss(loss_b), atol = TOL)
    assert torch.allclose(quantized_a[:, :VALID], quantized_b[:, :VALID], atol = TOL)
    assert torch.equal(indices_a[:, :VALID], indices_b[:, :VALID])

    total_loss(loss_a).backward()
    total_loss(loss_b).backward()

    assert torch.allclose(valid_grad(input_a.grad, channel_first), valid_grad(input_b.grad, channel_first), atol = TOL)

    if check_padding_grads:
        assert (padding_grad(input_a.grad, channel_first) == 0.).all()
        assert (padding_grad(input_b.grad, channel_first) == 0.).all()


def assert_all_valid_mask_is_identity(make_quantizer, forward_kwargs = dict(), channel_first = False):
    x, _ = make_batch()
    x = x[:, :VALID]

    full_mask = torch.ones(BATCH, VALID, dtype = torch.bool)

    torch.manual_seed(42)
    with_mask = make_quantizer()
    without_mask = fresh(with_mask)

    with_mask.train()
    without_mask.train()

    if channel_first:
        x_masked = x.transpose(1, 2)
        x_plain = x.transpose(1, 2)
    else:
        x_masked = x
        x_plain = x

    rng_state = torch.get_rng_state()

    out_a = with_mask(x_masked, mask = full_mask, **forward_kwargs)

    torch.set_rng_state(rng_state)

    out_b = without_mask(x_plain, **forward_kwargs)

    quantized_a, indices_a, loss_a = split_output(out_a, channel_first)
    quantized_b, indices_b, loss_b = split_output(out_b, channel_first)

    assert torch.allclose(quantized_a, quantized_b, atol = TOL)
    assert torch.equal(indices_a, indices_b)
    assert torch.allclose(total_loss(loss_a), total_loss(loss_b), atol = TOL)


single_quantizer_kwargs = dict(
    default = dict(),
    cosine_sim = dict(use_cosine_sim = True),
    codebook_dim = dict(codebook_dim = 8),
    multi_head_separate = dict(heads = 2, separate_codebook_per_head = True),
    multi_head_shared = dict(heads = 2),
    cross_entropy_commitment = dict(commitment_use_cross_entropy_loss = True),
    codebook_diversity = dict(codebook_diversity_loss_weight = 0.1),
    kmeans_init = dict(kmeans_init = True),
    affine_param = dict(affine_param = True),
    learnable_codebook = dict(learnable_codebook = True, ema_update = False),
    orthogonal_active_codes = dict(orthogonal_reg_weight = 0.1, orthogonal_reg_active_codes_only = True),
    dead_code_replacement = dict(dead_code_threshold_ratio = 0.4),
    stochastic_codes = dict(stochastic_sample_codes = True, sample_codebook_temp = 0.5),
)

residual_quantizer_kwargs = dict(
    default = dict(num_quantizers = 3, codebook_size = 16),
    shared_codebook = dict(num_quantizers = 3, codebook_size = 16, shared_codebook = True),
    shared_codebook_dead_code = dict(num_quantizers = 3, codebook_size = 16, shared_codebook = True, dead_code_threshold_ratio = 0.4),
    implicit_neural_codebook = dict(num_quantizers = 3, codebook_size = 16, implicit_neural_codebook = True),
    cosine_sim = dict(num_quantizers = 3, codebook_size = 16, use_cosine_sim = True),
    beam_search = dict(num_quantizers = 3, codebook_size = 16, beam_size = 2),
    codebook_dim = dict(num_quantizers = 3, codebook_size = 16, codebook_dim = 8),
)


@param('kwargs', single_quantizer_kwargs.values(), ids = single_quantizer_kwargs.keys())
def test_masked_vector_quantize_matches_unpadded(kwargs):
    assert_masked_matches_unpadded(lambda: VectorQuantize(dim = DIM, codebook_size = 16, **kwargs))


@param('kwargs', single_quantizer_kwargs.values(), ids = single_quantizer_kwargs.keys())
def test_masked_vector_quantize_ignores_padding_values(kwargs):
    assert_padding_value_independent(lambda: VectorQuantize(dim = DIM, codebook_size = 16, **kwargs))


@param('kwargs', single_quantizer_kwargs.values(), ids = single_quantizer_kwargs.keys())
def test_all_valid_mask_is_identity_for_vector_quantize(kwargs):
    assert_all_valid_mask_is_identity(lambda: VectorQuantize(dim = DIM, codebook_size = 16, **kwargs))


@param('kwargs', residual_quantizer_kwargs.values(), ids = residual_quantizer_kwargs.keys())
def test_masked_residual_vq_matches_unpadded(kwargs):
    assert_masked_matches_unpadded(lambda: ResidualVQ(dim = DIM, **kwargs))


@param('kwargs', residual_quantizer_kwargs.values(), ids = residual_quantizer_kwargs.keys())
def test_masked_residual_vq_ignores_padding_values(kwargs):
    assert_padding_value_independent(lambda: ResidualVQ(dim = DIM, **kwargs))


@param('kwargs', residual_quantizer_kwargs.values(), ids = residual_quantizer_kwargs.keys())
def test_all_valid_mask_is_identity_for_residual_vq(kwargs):
    assert_all_valid_mask_is_identity(lambda: ResidualVQ(dim = DIM, **kwargs))


def test_masked_channel_first():
    assert_masked_matches_unpadded(lambda: VectorQuantize(dim = DIM, codebook_size = 16, channel_last = False), channel_first = True)
    assert_padding_value_independent(lambda: VectorQuantize(dim = DIM, codebook_size = 16, channel_last = False), channel_first = True)
    assert_all_valid_mask_is_identity(lambda: VectorQuantize(dim = DIM, codebook_size = 16, channel_last = False), channel_first = True)


def test_masked_topk():
    assert_masked_matches_unpadded(lambda: VectorQuantize(dim = DIM, codebook_size = 16), forward_kwargs = dict(topk = 1))
    assert_padding_value_independent(lambda: VectorQuantize(dim = DIM, codebook_size = 16), forward_kwargs = dict(topk = 1))

    # with an auxiliary loss that is broadcast over the topk positions

    with_diversity = lambda: VectorQuantize(dim = DIM, codebook_size = 16, codebook_diversity_loss_weight = 0.1)

    assert_masked_matches_unpadded(with_diversity, forward_kwargs = dict(topk = 2))
    assert_padding_value_independent(with_diversity, forward_kwargs = dict(topk = 2))


@param('return_zeros_for_masked_padding', (True, False))
def test_masked_padding_output(return_zeros_for_masked_padding):
    assert_masked_matches_unpadded(
        lambda: VectorQuantize(dim = DIM, codebook_size = 16, return_zeros_for_masked_padding = return_zeros_for_masked_padding),
        check_loss_padding_grads = return_zeros_for_masked_padding,
        expected_padding = 'zeros' if return_zeros_for_masked_padding else 'input'
    )


def test_masked_quantize_dropout():
    kwargs = dict(num_quantizers = 3, codebook_size = 16, quantize_dropout = True)
    forward_kwargs = dict(rand_quantize_dropout_fixed_seed = 7)

    assert_masked_matches_unpadded(lambda: ResidualVQ(dim = DIM, **kwargs), forward_kwargs = forward_kwargs)
    assert_padding_value_independent(lambda: ResidualVQ(dim = DIM, **kwargs), forward_kwargs = forward_kwargs)


def test_masked_lens():
    x, mask = make_batch()

    lens = torch.full((BATCH,), VALID)

    torch.manual_seed(42)
    by_lens = VectorQuantize(dim = DIM, codebook_size = 16)
    by_mask = fresh(by_lens)

    by_lens.train()
    by_mask.train()

    rng_state = torch.get_rng_state()

    quantized_lens, indices_lens, loss_lens = by_lens(x, lens = lens)[:3]

    torch.set_rng_state(rng_state)

    quantized_mask, indices_mask, loss_mask = by_mask(x, mask = mask)[:3]

    assert torch.allclose(quantized_lens, quantized_mask, atol = TOL)
    assert torch.equal(indices_lens, indices_mask)
    assert torch.allclose(total_loss(loss_lens), total_loss(loss_mask), atol = TOL)
    assert (indices_lens[:, VALID:] == -1).all()


@param('training', (True, False))
def test_masked_channel_first_lens(training):
    x, _ = make_batch()
    x = x.transpose(1, 2)

    vq = VectorQuantize(dim = DIM, codebook_size = 16, channel_last = False)
    vq.train(training)

    reference = fresh(vq)

    lens = torch.full((BATCH,), VALID)

    quantized, indices, _ = vq(x, lens = lens)

    assert quantized.shape == x.shape
    assert indices.shape == (BATCH, LENGTH)
    assert (indices[:, VALID:] == -1).all()

    # a fresh copy, so that the codebook update from the first forward does not leak into the comparison

    expected = reference(x[:, :, :VALID])[0]
    assert torch.allclose(quantized[:, :, :VALID], expected, atol = TOL)


@param('kwargs', (
    dict(),
    dict(commitment_loss_weight = 1.),
    dict(frac_per_sample_entropy = 0.5),
), ids = ('default', 'commitment', 'fractional_entropy'))
def test_masked_lfq_matches_unpadded(kwargs):
    from vector_quantize_pytorch import LFQ

    x, mask = make_batch()

    torch.manual_seed(42)
    padded = LFQ(dim = DIM, codebook_size = 256, **kwargs)
    unpadded = fresh(padded)

    padded.train()
    unpadded.train()

    rng_state = torch.get_rng_state()

    quantized_a, indices_a, loss_a = padded(x, mask = mask, return_loss_breakdown = True)[0]

    torch.set_rng_state(rng_state)

    quantized_b, indices_b, loss_b = unpadded(x[:, :VALID])

    assert torch.allclose(loss_a, loss_b, atol = TOL)
    assert torch.allclose(quantized_a[:, :VALID], quantized_b, atol = TOL)
    assert torch.equal(indices_a[:, :VALID], indices_b)


def test_masked_residual_lfq_matches_unpadded():
    from vector_quantize_pytorch import ResidualLFQ

    x, mask = make_batch()

    torch.manual_seed(42)
    padded = ResidualLFQ(dim = DIM, num_quantizers = 3, codebook_size = 256)
    unpadded = fresh(padded)

    padded.train()
    unpadded.train()

    rng_state = torch.get_rng_state()

    quantized_a, indices_a, loss_a = padded(x, mask = mask)

    torch.set_rng_state(rng_state)

    quantized_b, indices_b, loss_b = unpadded(x[:, :VALID])

    assert torch.allclose(loss_a.sum(), loss_b.sum(), atol = TOL)
    assert torch.allclose(quantized_a[:, :VALID], quantized_b, atol = TOL)
    assert torch.equal(indices_a[:, :VALID], indices_b)


@param('make_quantizer', (
    lambda: VectorQuantize(dim = DIM, codebook_size = 16),
    lambda: VectorQuantize(dim = DIM, codebook_size = 16, codebook_diversity_loss_weight = 0.1),
    lambda: VectorQuantize(dim = DIM, codebook_size = 16, commitment_use_cross_entropy_loss = True),
    lambda: ResidualVQ(dim = DIM, num_quantizers = 3, codebook_size = 16),
), ids = ('vq', 'vq_diversity', 'vq_cross_entropy_commitment', 'residual_vq'))
def test_fully_masked_batch_is_finite(make_quantizer):
    x, _ = make_batch()

    empty_mask = torch.zeros(BATCH, LENGTH, dtype = torch.bool)

    quantizer = make_quantizer()
    quantizer.train()

    quantized, indices, loss = quantizer(x, mask = empty_mask)[:3]

    assert torch.isfinite(total_loss(loss)).all()
    assert (indices == -1).all()
    assert (quantized == 0.).all()


def test_fully_masked_lfq_batch_is_finite():
    from vector_quantize_pytorch import LFQ

    x, _ = make_batch()

    empty_mask = torch.zeros(BATCH, LENGTH, dtype = torch.bool)

    for kwargs in (dict(), dict(commitment_loss_weight = 1.)):
        quantizer = LFQ(dim = DIM, codebook_size = 256, **kwargs)
        quantizer.train()

        quantized, indices, loss = quantizer(x, mask = empty_mask)

        assert torch.isfinite(loss).all()
