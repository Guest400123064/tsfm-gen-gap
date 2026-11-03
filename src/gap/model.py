"""A minimal patch transformer for controlled next-patch experiments."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    """Root-mean-square normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, dim)
        self.w3 = nn.Linear(dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class PatchEmbedding(nn.Module):
    """Linear patch embedding with an optional GLU refinement."""

    def __init__(self, patch_size: int, hidden_size: int, use_glu: bool) -> None:
        super().__init__()
        self.pe = nn.Linear(patch_size, hidden_size)
        self.use_glu = use_glu
        if use_glu:
            self.norm = RMSNorm(hidden_size)
            self.ff = SwiGLU(hidden_size, hidden_size * 2)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        z = self.pe(patches)
        if not self.use_glu:
            return z
        return z + self.ff(self.norm(z))


class ResidualHead(nn.Module):
    """Pointwise residual MLP head with a SiLU activation.

    This mirrors the foundation-model output block:
    ``out(silu(hidden(x))) + residual(x)``. The residual path is what lets the
    head produce signed outputs (a bare ``silu(W x)`` cannot).
    """

    def __init__(self, dim: int, out_dim: int) -> None:
        super().__init__()
        self.hidden = nn.Linear(dim, dim, bias=False)
        self.act = nn.SiLU()
        self.out = nn.Linear(dim, out_dim, bias=False)
        self.residual = nn.Linear(dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.act(self.hidden(x))) + self.residual(x)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(batch, length, dim)
        return self.out(y)


class Block(nn.Module):
    """Pre-norm attention + SwiGLU residual block."""

    def __init__(self, dim: int, num_heads: int, ff_mult: int = 2) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, num_heads)
        self.norm2 = RMSNorm(dim)
        self.ff = SwiGLU(dim, dim * ff_mult)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ff(self.norm2(x))


def sinusoidal_positions(n: int, dim: int, base: float = 10000.0) -> torch.Tensor:
    """Sinusoidal position table of shape ``(n, dim)``."""
    position = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(base) / dim)
    )
    table = torch.zeros(n, dim)
    sin = torch.sin(position * div)
    cos = torch.cos(position * div)
    table[:, 0::2] = sin[:, : table[:, 0::2].shape[1]]
    table[:, 1::2] = cos[:, : table[:, 1::2].shape[1]]
    return table


class SimTFM(nn.Module):
    r"""A small causal patch transformer.

    Parameters
    ----------
    hidden_size : int, optional
        Residual width.
    num_attn_heads : int, optional
        Number of attention heads.
    num_layers : int, optional
        Number of transformer blocks.
    patch_size : int, optional
        Samples per patch.
    context_size : int, optional
        Training context length in samples; must be a multiple of ``patch_size``.
    use_glu : bool, optional
        Apply the nonlinear GLU refinement in the patch embedding. Default
        ``True``; both ends are nonlinear for consistency with the TSFMs.
    head_type : {"silu", "linear"}, optional
        Output head. ``"silu"`` is a pointwise residual MLP with a SiLU
        activation, matching the foundation-model output block; ``"linear"`` is
        the ablation.
    ff_mult : int, optional
        SwiGLU hidden-size multiplier.
    """

    def __init__(
        self,
        hidden_size: int = 128,
        num_attn_heads: int = 4,
        num_layers: int = 2,
        patch_size: int = 32,
        context_size: int = 512,
        use_glu: bool = True,
        head_type: str = "silu",
        ff_mult: int = 2,
    ) -> None:
        super().__init__()
        if patch_size <= 0 or context_size <= 0:
            raise ValueError("patch_size and context_size must be positive")
        if hidden_size <= 0 or num_attn_heads <= 0:
            raise ValueError("hidden_size and num_attn_heads must be positive")
        if context_size % patch_size:
            raise ValueError("context_size must be a multiple of patch_size")
        if head_type not in {"silu", "linear"}:
            raise ValueError("head_type must be 'silu' or 'linear'")

        self.hidden_size = hidden_size
        self.num_attn_heads = num_attn_heads
        self.num_layers = num_layers
        self.patch_size = patch_size
        self.context_size = context_size
        self.num_patches = context_size // patch_size
        self.head_type = head_type

        self.encoder = PatchEmbedding(patch_size, hidden_size, use_glu)
        self.blocks = nn.ModuleList(
            [Block(hidden_size, num_attn_heads, ff_mult) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(hidden_size)
        self.head: nn.Module = (
            ResidualHead(hidden_size, patch_size)
            if head_type == "silu"
            else nn.Linear(hidden_size, patch_size, bias=False)
        )
        self.pos: torch.Tensor = sinusoidal_positions(self.num_patches + 1, hidden_size)

    def pat(self, x: torch.Tensor) -> torch.Tensor:
        r"""``(B, T)`` or ``(B, T, 1)`` -> ``(B, T // patch_size, patch_size)``."""
        x = torch.atleast_2d(x)
        if x.ndim == 3:
            if x.size(-1) != 1:
                raise ValueError("the last dimension must have size 1")
            x = x.squeeze(-1)
        if x.ndim != 2:
            raise ValueError("x must have shape (B, T) or (B, T, 1)")
        if x.size(1) == 0:
            raise ValueError("T must be positive")
        if x.size(1) % self.patch_size:
            raise ValueError("T must be a multiple of patch_size")
        return x.unfold(1, self.patch_size, self.patch_size)

    def map(self, patches: torch.Tensor) -> torch.Tensor:
        """Embed patches ``(B, N, P)`` into ``(B, N, hidden)``."""
        return self.encoder(patches)

    def agg(self, z: torch.Tensor) -> torch.Tensor:
        """Run the causal stack over patch embeddings."""
        if z.size(1) > self.pos.size(0):
            raise ValueError("sequence is longer than the position table")
        z = z + self.pos[: z.size(1)].to(z.device, z.dtype)
        for block in self.blocks:
            z = block(z)
        return self.norm(z)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(prediction, hidden, patch_embedding)``."""
        z = self.map(self.pat(x))
        h = self.agg(z)
        return self.head(h), h, z

    def rollout(self, x: torch.Tensor, num_patches: int = 1) -> torch.Tensor:
        r"""Autoregressively forecast ``num_patches`` patches after ``x``.

        Each step predicts the next patch from the current window, appends it,
        and drops the oldest patch. Returns ``(B, num_patches, patch_size)``.
        """
        if num_patches < 1:
            raise ValueError("num_patches must be positive")
        z = self.map(self.pat(x))
        out = []
        for _ in range(num_patches):
            h = self.agg(z)
            p_next = self.head(h[:, -1:])
            out.append(p_next)
            z = torch.cat([z[:, 1:], self.map(p_next)], dim=1)
        return torch.cat(out, dim=1)
