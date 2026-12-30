"""Discrete linear diagonal State-Space Model (SSM) in PyTorch.

Equations at each discrete time step t:
    h[t]       = A_bar * h[t-1] + B_bar * x[t]
    y_hat[t+1] = C @ h[t] + D * x[t]

where:
    - h[t]   is the hidden state vector of size state_dim (default: 16).
    - x[t]   is the current scalar input observation.
    - A_bar  is the diagonal state transition vector constrained to (0, 1)
             via A_bar = sigmoid(theta). Each element is a retention factor.
    - B_bar  maps the scalar input into each hidden state component.
    - C      reads the hidden state out to a scalar prediction.
    - D      provides a direct skip connection from x[t] to y_hat[t+1].

All parameters are shared across time steps, so the same model works on any
sequence length T without changing dimensions or retraining.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DiagonalSSM(nn.Module):
    """A discrete-time linear SSM with a learnable diagonal transition matrix."""

    def __init__(
        self,
        state_dim: int = 16,
        retention_init_range: tuple[float, float] = (0.2, 0.95),
    ) -> None:
        """Initialize the SSM parameters.

        Args:
            state_dim: Number of hidden state components (16 for the project).
            retention_init_range: Initial (min, max) retention values for A_bar,
                spaced evenly across state dimensions so the model starts with
                both fast- and slow-decaying memory modes.
        """
        super().__init__()
        if state_dim <= 0:
            raise ValueError(f"state_dim must be positive, got {state_dim}")
        low, high = retention_init_range
        if not (0.0 < low <= high < 1.0):
            raise ValueError(
                f"retention_init_range must satisfy 0 < low <= high < 1, got {retention_init_range}"
            )

        self.state_dim = state_dim

        # Unconstrained parameter theta; A_bar = sigmoid(theta) stays strictly in (0, 1).
        if state_dim == 1:
            init_a_bar = torch.tensor([(low + high) / 2.0])
        else:
            init_a_bar = torch.linspace(low, high, state_dim)
        self.theta = nn.Parameter(torch.logit(init_a_bar))

        # Input gain (B_bar), readout (C), and direct skip (D).
        self.B_bar = nn.Parameter(torch.randn(state_dim) * 0.1)
        self.C = nn.Parameter(torch.randn(state_dim) * 0.1)
        self.D = nn.Parameter(torch.zeros(1))

    @property
    def A_bar(self) -> torch.Tensor:
        """Diagonal retention factors, strictly in (0, 1), shape [state_dim]."""
        return torch.sigmoid(self.theta)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Create an independent zero hidden state of shape [B, state_dim]."""
        return torch.zeros(batch_size, self.state_dim, device=device, dtype=dtype)

    def step(
        self,
        x_t: torch.Tensor,
        h_prev: torch.Tensor,
        a_bar: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance the SSM by one time step.

        Args:
            x_t: Current scalar inputs for the batch, shape [B].
            h_prev: Previous hidden states, shape [B, state_dim].
            a_bar: Optional precomputed sigmoid(theta) to avoid recomputing it
                inside a time loop.

        Returns:
            y_t: Next-step predictions y_hat[t+1], shape [B].
            h_next: Updated hidden states h[t], shape [B, state_dim].
        """
        if a_bar is None:
            a_bar = self.A_bar

        # x_t[:, None] broadcasts [B, 1] with B_bar [state_dim] -> [B, state_dim]
        h_next = a_bar * h_prev + x_t.unsqueeze(-1) * self.B_bar
        y_t = h_next @ self.C + self.D * x_t
        return y_t, h_next

    def forward(
        self,
        x: torch.Tensor,
        h0: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the SSM recurrently over a batch of variable-length sequences.

        Args:
            x: Input sequences of shape [B, T].
            h0: Optional initial state of shape [B, state_dim]. Defaults to zeros.
            return_state: If True, also return the final hidden state h[T-1].

        Returns:
            preds: One-step-ahead predictions of shape [B, T].
            h (optional): Final hidden state of shape [B, state_dim].
        """
        if x.ndim != 2:
            raise ValueError(f"Expected 2D input [B, T], got shape {tuple(x.shape)}")

        batch_size, seq_len = x.shape
        if seq_len == 0:
            raise ValueError("Sequence length T must be positive")
        if h0 is None:
            h = self.init_state(batch_size, device=x.device, dtype=x.dtype)
        else:
            if h0.shape != (batch_size, self.state_dim):
                raise ValueError(
                    f"Expected h0 shape {(batch_size, self.state_dim)}, got {tuple(h0.shape)}"
                )
            h = h0

        # Compute A_bar once for the whole sequence since parameters are time-invariant.
        a_bar = self.A_bar
        outputs: list[torch.Tensor] = []

        for t in range(seq_len):
            y_t, h = self.step(x[:, t], h, a_bar=a_bar)
            outputs.append(y_t)

        # Stack T tensors of shape [B] along time -> [B, T]
        preds = torch.stack(outputs, dim=1)
        if return_state:
            return preds, h
        return preds


if __name__ == "__main__":
    model = DiagonalSSM(state_dim=16)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"DiagonalSSM(state_dim={model.state_dim}) | trainable parameters: {n_params}")
    print(f"Initial A_bar range: [{model.A_bar.min():.4f}, {model.A_bar.max():.4f}]")

    for seq_len in (32, 64, 96):
        sample = torch.randn(4, seq_len)
        out = model(sample)
        print(f"T={seq_len:>2d}: input={tuple(sample.shape)} -> output={tuple(out.shape)}")
