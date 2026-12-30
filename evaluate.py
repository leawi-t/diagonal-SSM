"""Evaluate the trained DiagonalSSM checkpoint and generate all required plots.

Evaluations performed (without retraining or modifying the checkpoint):
1. Untouched test split (200 sequences, T=64): held-out one-step MSE and plots
   for 3 unseen sequences.
2. Length generalization (fresh sequences, T=32 and T=96): MSE and prediction
   plots using the exact same 49-parameter model and 16-dim state.
3. 16-step forecasting extension on the 200 untouched test sequences:
   observe indices 0..31 (32 values), predict indices 32..47 (16 values).
   Compare:
     - One-step SSM (observed inputs at every step)
     - Autoregressive rollout SSM (feeds its own predictions back in)
     - One-step persistence baseline (previous observed value)
     - Multi-step persistence baseline (repeats x[31] for all 16 steps)
   Save aggregate MSE, horizon-wise (1..16) MSE, and plots in results/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data import SPLIT_CONFIG, assert_target_shift, generate_sine_split
from model import DiagonalSSM

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CHECKPOINT_PATH = RESULTS_DIR / "best_model.pt"

# Fresh independent seeds for variable-length evaluation (disjoint from train/val/test)
LENGTH_EVAL_CONFIG = {
    32: {"num_sequences": 200, "seed": 3200},
    96: {"num_sequences": 200, "seed": 9600},
}

CONTEXT_LEN = 32
FORECAST_HORIZON = 16
EXAMPLE_INDICES = (0, 1, 2)  # First 3 unseen test sequences for plotted examples


def load_trained_model(checkpoint_path: Path = CHECKPOINT_PATH) -> tuple[DiagonalSSM, dict]:
    """Load the best validation checkpoint saved by train.py."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = DiagonalSSM(
        state_dim=config["state_dim"],
        retention_init_range=(config["retention_init_low"], config["retention_init_high"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def one_step_forecast(
    model: DiagonalSSM,
    x_full: torch.Tensor,
    context_len: int = CONTEXT_LEN,
    horizon: int = FORECAST_HORIZON,
) -> torch.Tensor:
    """Predict future values x[context_len .. context_len + horizon - 1] using true inputs.

    Starts from zero state, reads the observed context x[0..context_len-1],
    then keeps receiving the actual preceding input x[t] before predicting x[t+1].
    """
    end_idx = context_len + horizon - 1
    with torch.no_grad():
        all_preds = model(x_full[:, :end_idx])
    # Index (context_len - 1) predicts x[context_len]; index (end_idx - 1) predicts x[end_idx]
    return all_preds[:, context_len - 1 : end_idx]


def autoregressive_rollout(
    model: DiagonalSSM,
    context: torch.Tensor,
    horizon: int = FORECAST_HORIZON,
) -> torch.Tensor:
    """Forecast `horizon` future steps using ONLY `context` (no true future inputs).

    Args:
        model: Trained DiagonalSSM in eval mode.
        context: Observed prefix tensor of shape [B, context_len], holding x[0..context_len-1].
        horizon: Number of future steps to predict without observations.

    Returns:
        preds: Tensor of shape [B, horizon], predicting x[context_len .. context_len+horizon-1].
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")

    with torch.no_grad():
        # Run observed context once and keep final hidden state h[context_len - 1]
        context_preds, h = model(context, return_state=True)
        a_bar = model.A_bar

        # Last context prediction uses x[context_len - 1] -> predicts x[context_len]
        next_pred = context_preds[:, -1]
        preds: list[torch.Tensor] = [next_pred]

        # Feed each predicted value back into the model while preserving hidden state h
        for _ in range(horizon - 1):
            next_pred, h = model.step(next_pred, h, a_bar=a_bar)
            preds.append(next_pred)

    return torch.stack(preds, dim=1)


def compute_horizon_mse(preds: torch.Tensor, targets: torch.Tensor) -> tuple[float, list[float]]:
    """Return aggregate MSE and per-horizon MSE list of length `horizon`."""
    sq_err = (preds - targets) ** 2
    aggregate = sq_err.mean().item()
    per_horizon = sq_err.mean(dim=0).tolist()
    return aggregate, per_horizon


def plot_one_step_examples(
    targets: torch.Tensor,
    preds: torch.Tensor,
    save_path: Path,
    title_prefix: str = "Test Sequence",
    indices: tuple[int, ...] = EXAMPLE_INDICES,
) -> None:
    """Plot predicted vs. true values for several unseen sequences."""
    fig, axes = plt.subplots(len(indices), 1, figsize=(9.5, 2.7 * len(indices)), sharex=True)
    if len(indices) == 1:
        axes = [axes]

    t = list(range(1, targets.shape[1] + 1))  # target indices are x[1..T]
    for ax, idx in zip(axes, indices):
        mse = ((preds[idx] - targets[idx]) ** 2).mean().item()
        ax.plot(t, targets[idx].tolist(), label="Target", linewidth=1.8)
        ax.plot(t, preds[idx].tolist(), label="SSM prediction", linewidth=1.4, linestyle="--")
        ax.set_ylabel("x[t]")
        ax.set_title(f"{title_prefix} #{idx}  (MSE = {mse:.6f})")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time step (target index t)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_length_generalization(
    results_by_len: dict[int, tuple[torch.Tensor, torch.Tensor, float]],
    save_path: Path,
    example_idx: int = 0,
) -> None:
    """Compare predictions vs. targets for fresh T=32 and T=96 sequences."""
    lengths = sorted(results_by_len.keys())
    fig, axes = plt.subplots(len(lengths), 1, figsize=(9.5, 3.1 * len(lengths)))
    if len(lengths) == 1:
        axes = [axes]

    for ax, seq_len in zip(axes, lengths):
        targets, preds, full_mse = results_by_len[seq_len]
        t = list(range(1, seq_len + 1))
        seq_mse = ((preds[example_idx] - targets[example_idx]) ** 2).mean().item()
        ax.plot(t, targets[example_idx].tolist(), label="Target", linewidth=1.8)
        ax.plot(t, preds[example_idx].tolist(), label="SSM prediction", linewidth=1.4, linestyle="--")
        ax.set_ylabel("x[t]")
        ax.set_xlabel("Time step (target index t)")
        ax.set_title(
            f"Fresh Length T = {seq_len} (Sequence #{example_idx}, seq MSE = {seq_mse:.6f} | "
            f"split MSE = {full_mse:.6f})"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_forecast_examples(
    x_test: torch.Tensor,
    targets_future: torch.Tensor,
    one_step_preds: torch.Tensor,
    rollout_preds: torch.Tensor,
    persistence_preds: torch.Tensor,
    save_path: Path,
    indices: tuple[int, ...] = EXAMPLE_INDICES,
) -> None:
    """Plot observed context + 16-step actual future vs. model and baseline forecasts."""
    fig, axes = plt.subplots(len(indices), 1, figsize=(10, 3.0 * len(indices)), sharex=True)
    if len(indices) == 1:
        axes = [axes]

    t_context = list(range(CONTEXT_LEN))
    t_future = list(range(CONTEXT_LEN, CONTEXT_LEN + FORECAST_HORIZON))

    for ax, idx in zip(axes, indices):
        ax.plot(t_context, x_test[idx, :CONTEXT_LEN].tolist(), color="black", linewidth=1.6, label="Observed context (0-31)")
        ax.plot(t_future, targets_future[idx].tolist(), color="tab:blue", linewidth=2.0, label="True future (32-47)")
        ax.plot(t_future, one_step_preds[idx].tolist(), color="tab:green", linewidth=1.5, linestyle="--", marker="o", markersize=3, label="One-step SSM")
        ax.plot(t_future, rollout_preds[idx].tolist(), color="tab:red", linewidth=1.6, linestyle="-.", marker="s", markersize=3, label="16-step rollout SSM")
        ax.plot(t_future, persistence_preds[idx].tolist(), color="tab:gray", linewidth=1.2, linestyle=":", label="Persistence (x[31])")
        ax.axvline(CONTEXT_LEN - 0.5, color="black", linestyle=":", linewidth=1.1, alpha=0.7)

        r_mse = ((rollout_preds[idx] - targets_future[idx]) ** 2).mean().item()
        o_mse = ((one_step_preds[idx] - targets_future[idx]) ** 2).mean().item()
        ax.set_ylabel("x[t]")
        ax.set_title(f"Test Sequence #{idx}  |  one-step MSE = {o_mse:.5f}, rollout MSE = {r_mse:.4f}")
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 1.0),
        frameon=True,
    )
    axes[-1].set_xlabel("Time step t")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_horizon_errors(horizon_mses: dict[str, list[float]], save_path: Path) -> None:
    """Plot MSE at each forecast horizon (1..16) on linear and log scales."""
    horizons = list(range(1, FORECAST_HORIZON + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    styles = [
        ("one_step_ssm", "One-step SSM (observed)", "tab:green", "--", "o"),
        ("rollout_ssm", "Rollout SSM (autoregressive)", "tab:red", "-", "s"),
        ("one_step_persistence", "One-step persistence", "tab:orange", ":", "^"),
        ("rollout_persistence", "Multi-step persistence", "tab:gray", "-.", "d"),
    ]

    for ax, use_log in zip(axes, (False, True)):
        for key, label, color, ls, marker in styles:
            ax.plot(
                horizons,
                horizon_mses[key],
                label=label,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=4,
                linewidth=1.7,
            )
        ax.set_xlabel("Forecast horizon (steps ahead)")
        ax.set_ylabel("MSE")
        ax.set_xticks(horizons)
        ax.set_title("Horizon Error (Log Scale)" if use_log else "Horizon Error (Linear Scale)")
        if use_log:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate() -> dict:
    """Run all required evaluations and save metrics and plots to results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model, checkpoint = load_trained_model()
    print(
        f"Loaded checkpoint from epoch {checkpoint['best_epoch']} "
        f"(val MSE = {checkpoint['best_val_mse']:.6f})"
    )

    # 1. Untouched test split (T = 64)
    x_test, y_test = generate_sine_split(
        num_sequences=SPLIT_CONFIG["test"]["num_sequences"],
        seq_len=64,
        seed=SPLIT_CONFIG["test"]["seed"],
    )
    assert_target_shift(x_test, y_test)
    with torch.no_grad():
        test_preds = model(x_test)
    test_mse = ((test_preds - y_test) ** 2).mean().item()
    test_persistence_mse = ((x_test - y_test) ** 2).mean().item()
    print(f"\n[Test T=64] SSM MSE: {test_mse:.6f} | Persistence MSE: {test_persistence_mse:.6f}")

    plot_one_step_examples(
        y_test,
        test_preds,
        RESULTS_DIR / "test_predictions_64.png",
        title_prefix="Untouched Test Sequence (T=64)",
    )

    # 2. Variable-length generalization (fresh T = 32 and T = 96, no retraining)
    length_metrics: dict[str, dict] = {}
    length_plot_data: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for seq_len, cfg in LENGTH_EVAL_CONFIG.items():
        x_len, y_len = generate_sine_split(
            num_sequences=cfg["num_sequences"],
            seq_len=seq_len,
            seed=cfg["seed"],
        )
        assert_target_shift(x_len, y_len)
        with torch.no_grad():
            preds_len = model(x_len)
        mse_len = ((preds_len - y_len) ** 2).mean().item()
        pers_mse_len = ((x_len - y_len) ** 2).mean().item()
        length_metrics[str(seq_len)] = {
            "num_sequences": cfg["num_sequences"],
            "seed": cfg["seed"],
            "ssm_mse": mse_len,
            "persistence_mse": pers_mse_len,
        }
        length_plot_data[seq_len] = (y_len, preds_len, mse_len)
        print(
            f"[Fresh T={seq_len}] SSM MSE: {mse_len:.6f} | Persistence MSE: {pers_mse_len:.6f}"
        )

    plot_length_generalization(length_plot_data, RESULTS_DIR / "length_generalization.png")

    # 3. 16-step forecasting from 32 observed steps on untouched test sequences
    context = x_test[:, :CONTEXT_LEN]                                    # x[0..31]
    future_targets = y_test[:, CONTEXT_LEN - 1 : CONTEXT_LEN - 1 + FORECAST_HORIZON]  # x[32..47]
    # Double-check target alignment against x_test[:, 32:48]
    assert torch.equal(future_targets, x_test[:, CONTEXT_LEN : CONTEXT_LEN + FORECAST_HORIZON])

    one_step_preds = one_step_forecast(model, x_test, CONTEXT_LEN, FORECAST_HORIZON)
    rollout_preds = autoregressive_rollout(model, context, FORECAST_HORIZON)
    one_step_pers = x_test[:, CONTEXT_LEN - 1 : CONTEXT_LEN - 1 + FORECAST_HORIZON]  # x[31..46]
    rollout_pers = context[:, -1:].expand(-1, FORECAST_HORIZON)                      # repeat x[31]

    forecast_methods = {
        "one_step_ssm": one_step_preds,
        "rollout_ssm": rollout_preds,
        "one_step_persistence": one_step_pers,
        "rollout_persistence": rollout_pers,
    }

    agg_mses: dict[str, float] = {}
    horizon_mses: dict[str, list[float]] = {}
    print("\n[16-Step Forecast | Context 0-31 -> Targets 32-47]")
    for name, preds in forecast_methods.items():
        agg, per_h = compute_horizon_mse(preds, future_targets)
        agg_mses[name] = agg
        horizon_mses[name] = per_h
        print(
            f"  {name:22s} | aggregate MSE: {agg:.6f} | "
            f"h=1: {per_h[0]:.6f} | h=8: {per_h[7]:.6f} | h=16: {per_h[15]:.6f}"
        )

    plot_forecast_examples(
        x_test,
        future_targets,
        one_step_preds,
        rollout_preds,
        rollout_pers,
        RESULTS_DIR / "forecast_comparison.png",
    )
    plot_horizon_errors(horizon_mses, RESULTS_DIR / "horizon_error_curve.png")

    metrics = {
        "checkpoint": {
            "path": str(CHECKPOINT_PATH.name),
            "best_epoch": checkpoint["best_epoch"],
            "best_val_mse": checkpoint["best_val_mse"],
            "config": checkpoint["config"],
        },
        "test_split_64": {
            "num_sequences": SPLIT_CONFIG["test"]["num_sequences"],
            "seed": SPLIT_CONFIG["test"]["seed"],
            "ssm_mse": test_mse,
            "persistence_mse": test_persistence_mse,
        },
        "length_generalization": length_metrics,
        "forecast_32_to_16": {
            "context_len": CONTEXT_LEN,
            "horizon": FORECAST_HORIZON,
            "aggregate_mse": agg_mses,
            "horizon_mse": horizon_mses,
        },
        "learned_parameters": {
            "A_bar": model.A_bar.detach().tolist(),
            "D": model.D.detach().item(),
        },
    }

    metrics_path = RESULTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved metrics and plots to {RESULTS_DIR}")
    return metrics


if __name__ == "__main__":
    evaluate()
