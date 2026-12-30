"""Train the 16-dimensional DiagonalSSM on next-step sine-wave prediction.

Saves the best validation checkpoint, training history, and loss curve into
results/. The test split is NEVER loaded or touched during training or model
selection.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import (
    AMPLITUDE_RANGE,
    DEFAULT_SEQ_LEN,
    OMEGA_RANGE,
    PHASE_RANGE,
    SPLIT_CONFIG,
    assert_target_shift,
    generate_sine_split,
    make_dataloader,
)
from model import DiagonalSSM

RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass
class TrainConfig:
    """All recorded hyperparameters and seeds for a reproducible training run."""

    state_dim: int = 16
    retention_init_low: float = 0.2
    retention_init_high: float = 0.95
    seq_len: int = DEFAULT_SEQ_LEN
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 0.01
    optimizer: str = "Adam"
    loss_fn: str = "MSELoss"
    model_seed: int = 7
    shuffle_seed: int = 42


def evaluate_mse(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Compute exact sequence-weighted mean squared error over a DataLoader."""
    model.eval()
    total_squared_error = 0.0
    total_elements = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            preds = model(inputs)
            loss = criterion(preds, targets)
            total_squared_error += loss.item() * targets.numel()
            total_elements += targets.numel()

    return total_squared_error / total_elements


def plot_loss_curve(
    train_losses: list[float],
    val_losses: list[float],
    best_epoch: int,
    save_path: Path,
) -> None:
    """Save a two-panel (linear and log scale) train/validation MSE loss plot."""
    epochs = list(range(1, len(train_losses) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    for ax, use_log in zip(axes, (False, True)):
        ax.plot(epochs, train_losses, label="Train MSE", linewidth=1.8)
        ax.plot(epochs, val_losses, label="Val MSE", linewidth=1.8, linestyle="--")
        ax.axvline(
            best_epoch,
            color="gray",
            linestyle=":",
            linewidth=1.2,
            label=f"Best epoch ({best_epoch})",
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE")
        ax.set_title("Loss Curve (Log Scale)" if use_log else "Loss Curve (Linear Scale)")
        if use_log:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def train(config: TrainConfig = TrainConfig()) -> dict:
    """Run training, keep the best validation checkpoint, and save artifacts."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")  # Tiny 49-parameter model trains in seconds on CPU

    # Fix model initialization seed for reproducibility
    torch.manual_seed(config.model_seed)

    # Load ONLY train and validation splits (test split stays untouched)
    x_train, y_train = generate_sine_split(
        num_sequences=SPLIT_CONFIG["train"]["num_sequences"],
        seq_len=config.seq_len,
        seed=SPLIT_CONFIG["train"]["seed"],
    )
    x_val, y_val = generate_sine_split(
        num_sequences=SPLIT_CONFIG["val"]["num_sequences"],
        seq_len=config.seq_len,
        seed=SPLIT_CONFIG["val"]["seed"],
    )
    assert_target_shift(x_train, y_train)
    assert_target_shift(x_val, y_val)

    train_loader = make_dataloader(
        x_train,
        y_train,
        batch_size=config.batch_size,
        shuffle=True,
        seed=config.shuffle_seed,
    )
    val_loader = make_dataloader(
        x_val,
        y_val,
        batch_size=config.batch_size,
        shuffle=False,
    )

    model = DiagonalSSM(
        state_dim=config.state_dim,
        retention_init_range=(config.retention_init_low, config.retention_init_high),
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_mse = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None

    print(
        f"Training DiagonalSSM(state_dim={config.state_dim}) | "
        f"params={sum(p.numel() for p in model.parameters())} | "
        f"epochs={config.epochs} | lr={config.learning_rate} | "
        f"batch_size={config.batch_size} | device={device}"
    )

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_se = 0.0
        running_elements = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            preds = model(inputs)
            loss = criterion(preds, targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            optimizer.step()

            running_se += loss.item() * targets.numel()
            running_elements += targets.numel()

        train_mse = running_se / running_elements
        val_mse = evaluate_mse(model, val_loader, criterion, device)
        train_losses.append(train_mse)
        val_losses.append(val_mse)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            # Clone tensors so later optimizer steps cannot mutate our saved snapshot
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == config.epochs:
            print(
                f"Epoch {epoch:3d}/{config.epochs} | "
                f"train MSE: {train_mse:.6f} | val MSE: {val_mse:.6f}"
            )

    assert best_state_dict is not None
    model.load_state_dict(best_state_dict)
    learned_a_bar = model.A_bar.detach().cpu().tolist()
    learned_d = model.D.detach().cpu().item()

    checkpoint_path = RESULTS_DIR / "best_model.pt"
    torch.save(
        {
            "model_state_dict": best_state_dict,
            "config": asdict(config),
            "split_config": SPLIT_CONFIG,
            "sampling_ranges": {
                "amplitude": AMPLITUDE_RANGE,
                "omega": OMEGA_RANGE,
                "phase": PHASE_RANGE,
            },
            "best_epoch": best_epoch,
            "best_val_mse": best_val_mse,
        },
        checkpoint_path,
    )

    history = {
        "config": asdict(config),
        "split_config": SPLIT_CONFIG,
        "sampling_ranges": {
            "amplitude": AMPLITUDE_RANGE,
            "omega": OMEGA_RANGE,
            "phase": PHASE_RANGE,
        },
        "best_epoch": best_epoch,
        "best_val_mse": best_val_mse,
        "final_train_mse": train_losses[-1],
        "final_val_mse": val_losses[-1],
        "learned_A_bar": learned_a_bar,
        "learned_D": learned_d,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }
    history_path = RESULTS_DIR / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    loss_curve_path = RESULTS_DIR / "loss_curve.png"
    plot_loss_curve(train_losses, val_losses, best_epoch, loss_curve_path)

    print(
        f"\nBest validation MSE: {best_val_mse:.6f} at epoch {best_epoch}\n"
        f"Learned A_bar range: [{min(learned_a_bar):.4f}, {max(learned_a_bar):.4f}] | "
        f"learned D: {learned_d:.4f}\n"
        f"Saved checkpoint: {checkpoint_path}\n"
        f"Saved history:    {history_path}\n"
        f"Saved loss curve: {loss_curve_path}"
    )
    return history


if __name__ == "__main__":
    train()
