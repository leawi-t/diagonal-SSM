"""Sine-wave dataset generation for next-step SSM prediction.

Each example is an independent sine wave:
    x[t] = amplitude * sin(omega * t + phase)

Sampling ranges:
    amplitude ~ Uniform(0.5, 1.5)
    omega     ~ Uniform(0.05, 0.25) radians per step
    phase     ~ Uniform(0, 2 * pi)

For a sequence of input length T (default T = 64), we generate T + 1 raw values
(indices 0..T). Inputs are x[0..T-1] and targets are x[1..T], shifted by one step.
"""

from __future__ import annotations

import math

import torch
from torch.utils.data import DataLoader, TensorDataset

# Exact sampling ranges from the assignment specification
AMPLITUDE_RANGE = (0.5, 1.5)
OMEGA_RANGE = (0.05, 0.25)
PHASE_RANGE = (0.0, 2.0 * math.pi)

# Default sequence length (65 raw values -> 64 inputs, 64 targets)
DEFAULT_SEQ_LEN = 64

# Independent, recorded seeds and sequence counts for each split
SPLIT_CONFIG = {
    "train": {"num_sequences": 1000, "seed": 42},
    "val": {"num_sequences": 200, "seed": 123},
    "test": {"num_sequences": 200, "seed": 999},
}


def _sample_uniform(
    low: float,
    high: float,
    shape: tuple[int, ...],
    generator: torch.Generator,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sample values uniformly from [low, high) using a local RNG generator."""
    return low + (high - low) * torch.rand(shape, generator=generator, dtype=dtype)


def generate_sine_split(
    num_sequences: int,
    seq_len: int = DEFAULT_SEQ_LEN,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate independent sine-wave (inputs, targets) pairs of shape [N, T].

    Using a dedicated torch.Generator ensures each split is reproducible and
    completely independent of global RNG state and of the other splits.

    Args:
        num_sequences: Number of independent sine waves (N).
        seq_len: Number of input/target steps per sequence (T). Generates T + 1 raw values.
        seed: Random seed dedicated to this split.
        dtype: Floating-point tensor dtype (default: torch.float32).

    Returns:
        inputs:  Tensor of shape [num_sequences, seq_len], holding x[0..T-1].
        targets: Tensor of shape [num_sequences, seq_len], holding x[1..T].
    """
    if num_sequences <= 0:
        raise ValueError(f"num_sequences must be positive, got {num_sequences}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")

    generator = torch.Generator()
    generator.manual_seed(seed)

    # Shape [N, 1] so parameters broadcast cleanly across all time steps [1, T + 1]
    amplitude = _sample_uniform(*AMPLITUDE_RANGE, (num_sequences, 1), generator, dtype)
    omega = _sample_uniform(*OMEGA_RANGE, (num_sequences, 1), generator, dtype)
    phase = _sample_uniform(*PHASE_RANGE, (num_sequences, 1), generator, dtype)

    # Raw discrete time indices: 0, 1, ..., seq_len (total length = seq_len + 1)
    t = torch.arange(seq_len + 1, dtype=dtype).unsqueeze(0)
    raw = amplitude * torch.sin(omega * t + phase)  # [N, T + 1]

    # One-step-ahead shift: input x[t] predicts target x[t + 1]
    inputs = raw[:, :-1]   # x[0..T-1], shape [N, T]
    targets = raw[:, 1:]   # x[1..T],   shape [N, T]

    return inputs, targets


def generate_splits(
    seq_len: int = DEFAULT_SEQ_LEN,
    dtype: torch.dtype = torch.float32,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Generate the standard train, validation, and test splits using SPLIT_CONFIG."""
    return {
        name: generate_sine_split(
            num_sequences=cfg["num_sequences"],
            seq_len=seq_len,
            seed=cfg["seed"],
            dtype=dtype,
        )
        for name, cfg in SPLIT_CONFIG.items()
    }


def make_dataloader(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int = 32,
    shuffle: bool = False,
    seed: int | None = None,
) -> DataLoader:
    """Wrap (inputs, targets) tensors in a PyTorch DataLoader yielding [B, T] batches."""
    dataset = TensorDataset(inputs, targets) # glues input and target together
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def assert_target_shift(inputs: torch.Tensor, targets: torch.Tensor) -> None:
    """Verify exact one-step alignment: inputs[:, t+1] == targets[:, t] for all t."""
    assert inputs.shape == targets.shape, (
        f"Shape mismatch: inputs {inputs.shape} vs targets {targets.shape}"
    )
    assert inputs.ndim == 2 and inputs.shape[1] >= 2, (
        f"Expected 2D tensors with T >= 2, got {inputs.shape}"
    )
    # inputs[:, 1:] holds x[1..T-1]; targets[:, :-1] also holds x[1..T-1].
    assert torch.equal(inputs[:, 1:], targets[:, :-1]), (
        "Target shift check failed: inputs[:, 1:] does not match targets[:, :-1]"
    )


if __name__ == "__main__":
    splits = generate_splits()

    for name, (x, y) in splits.items():
        expected_n = SPLIT_CONFIG[name]["num_sequences"]
        assert x.shape == (expected_n, DEFAULT_SEQ_LEN), f"{name}: bad x shape {x.shape}"
        assert y.shape == (expected_n, DEFAULT_SEQ_LEN), f"{name}: bad y shape {y.shape}"
        assert_target_shift(x, y)
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        assert x.abs().max().item() <= AMPLITUDE_RANGE[1]
        assert y.abs().max().item() <= AMPLITUDE_RANGE[1]
        print(
            f"{name:>5s}: seed={SPLIT_CONFIG[name]['seed']:>3d}, "
            f"inputs={tuple(x.shape)}, targets={tuple(y.shape)}, "
            f"range=[{x.min().item():.3f}, {x.max().item():.3f}]"
        )

    # Confirm reproducibility for the same seed and independence across splits
    x_train_repeat, y_train_repeat = generate_sine_split(
        SPLIT_CONFIG["train"]["num_sequences"],
        DEFAULT_SEQ_LEN,
        SPLIT_CONFIG["train"]["seed"],
    )
    assert torch.equal(splits["train"][0], x_train_repeat)
    assert torch.equal(splits["train"][1], y_train_repeat)
    assert not torch.equal(splits["val"][0], splits["test"][0])

    # Verify DataLoader yields [B, 64] batches
    train_loader = make_dataloader(*splits["train"], batch_size=32, shuffle=True, seed=42)
    bx, by = next(iter(train_loader))
    assert bx.shape == (32, DEFAULT_SEQ_LEN) and by.shape == (32, DEFAULT_SEQ_LEN)
    assert_target_shift(bx, by)
    print(f"\nSample batch: inputs={tuple(bx.shape)}, targets={tuple(by.shape)}")
    print("All data.py assertions passed.")
