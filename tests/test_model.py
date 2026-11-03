import pytest
import torch
from torch import nn

from gap.model import ResidualHead, SimTFM


def make_model(
    *,
    hidden_size: int = 16,
    num_attn_heads: int = 4,
    num_layers: int = 1,
    patch_size: int = 8,
    context_size: int = 32,
    use_glu: bool = True,
    head_type: str = "silu",
) -> SimTFM:
    return SimTFM(
        hidden_size=hidden_size,
        num_attn_heads=num_attn_heads,
        num_layers=num_layers,
        patch_size=patch_size,
        context_size=context_size,
        use_glu=use_glu,
        head_type=head_type,
    )


def test_pat_shapes():
    model = make_model()
    x = torch.randn(2, 32)
    assert model.pat(x).shape == (2, 4, 8)
    assert model.pat(x[..., None]).shape == (2, 4, 8)


def test_pat_rejects_bad_length():
    model = make_model()
    with pytest.raises(ValueError):
        model.pat(torch.randn(2, 33))


def test_forward_shapes():
    model = make_model()
    x = torch.randn(2, 32)
    pred, h, z = model(x)
    assert pred.shape == (2, 4, 8)
    assert h.shape == (2, 4, 16)
    assert z.shape == (2, 4, 16)


def test_default_head_is_nonlinear():
    model = make_model()
    assert model.head_type == "silu"
    assert isinstance(model.head, ResidualHead)


def test_default_encoder_is_nonlinear():
    model = make_model()
    assert model.encoder.use_glu is True
    assert hasattr(model.encoder, "ff")


def test_linear_head_ablation():
    model = make_model(head_type="linear")
    assert isinstance(model.head, nn.Linear)


def test_invalid_head_type():
    with pytest.raises(ValueError):
        make_model(head_type="tanh")


def test_context_size_must_be_multiple_of_patch_size():
    with pytest.raises(ValueError):
        SimTFM(patch_size=8, context_size=30)


def test_use_glu_variant():
    model = make_model(use_glu=False)
    pred, _, _ = model(torch.randn(2, 32))
    assert pred.shape == (2, 4, 8)


def test_causal_attention():
    torch.manual_seed(0)
    model = make_model().eval()
    x = torch.randn(2, 32)
    x2 = x.clone()
    x2[:, -8:] += 1.0
    with torch.no_grad():
        _, h1, _ = model(x)
        _, h2, _ = model(x2)
    torch.testing.assert_close(h1[:, :-1], h2[:, :-1], atol=1e-6, rtol=1e-6)


def test_rollout_shapes_and_first_step():
    torch.manual_seed(0)
    model = make_model().eval()
    x = torch.randn(2, 32)
    with torch.no_grad():
        pred, _, _ = model(x)
        out = model.rollout(x, num_patches=3)
    assert out.shape == (2, 3, 8)
    torch.testing.assert_close(out[:, 0], pred[:, -1], atol=1e-6, rtol=1e-6)


def test_rollout_rejects_bad_num_patches():
    model = make_model()
    with pytest.raises(ValueError):
        model.rollout(torch.randn(2, 32), num_patches=0)
