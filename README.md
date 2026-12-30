# Discrete Linear SSM for Next-Step Sine-Wave Prediction

A small, self-contained PyTorch implementation of a 16-dimensional discrete-time linear State-Space Model (SSM) with diagonal retention dynamics, trained for one-step-ahead sine-wave prediction and evaluated on variable sequence lengths (`T = 32, 64, 96`) and 16-step autoregressive forecasting.

## Model Equations

At each discrete time step `t`:

$$h[t] = \bar{A} \odot h[t-1] + \bar{B} x[t]$$

$$\hat{y}[t+1] = C h[t] + D x[t]$$

- `h[t]` (`[B, 16]`): hidden state initialized to zero independently for every sequence.
- `A_bar = sigmoid(theta)` (`[16]`): learnable diagonal retention factors constrained strictly to `(0, 1)` for stable geometric decay.
- `B_bar` (`[16]`): learnable input projection weights.
- `C` (`[16]`): learnable readout weights.
- `D` (`[1]`): learnable direct skip weight from `x[t]` to `y_hat[t+1]`.
- Total trainable parameters: **49** (`16 + 16 + 16 + 1`), shared across all time steps so the same model accepts any sequence length `T >= 1`.

## Repository Layout

```text
SSM-training/
  README.md
  requirements.txt
  data.py              # Sine-wave dataset generation, split configs, target-shift assertion
  model.py             # DiagonalSSM PyTorch module (explicit recurrence and readout)
  train.py             # Training loop, validation checkpointing, loss curve plot
  evaluate.py          # Untouched test eval, T=32/96 eval, 16-step rollout + baselines + plots
  tests/
    test_ssm.py        # Unit tests for data, model sanity checks, and rollout integrity
  results/             # Generated checkpoints, metrics JSON, and plots
```

## Setup

Python 3.10+ (tested on Python 3.14, CPU only — no GPU required).

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

## How to Run (Clean Reproduction)

Run all commands from the repository root:

```bash
# 1. Verify data generation and target alignment
python data.py

# 2. Run unit tests (data, pulse check, retention bounds, D skip, shapes, rollout integrity)
python -m unittest discover -s tests -v

# 3. Train on train split, select best checkpoint on val split (test split is untouched)
python train.py

# 4. Evaluate best checkpoint on test split, fresh T=32/96 sets, and 16-step forecast
python evaluate.py
```

## Experiment Configuration & Seeds

### Dataset Specification

Independent sine waves `x[t] = amplitude * sin(omega * t + phase)`:

- `amplitude ~ Uniform(0.5, 1.5)`
- `omega ~ Uniform(0.05, 0.25)` radians per step
- `phase ~ Uniform(0, 2 * pi)`
- Each sequence generates `T + 1` raw values; `inputs = x[0..T-1]` and `targets = x[1..T]`.
- Each split uses its own local `torch.Generator()` so splits are reproducible and independent of global RNG state.

| Split | Sequences | Input Length `T` | Seed | Purpose |
| --- | ---: | ---: | ---: | --- |
| `train` | 1,000 | 64 | `42` | Fit model parameters |
| `val` | 200 | 64 | `123` | Select best checkpoint |
| `test` | 200 | 64 | `999` | Untouched final evaluation & 16-step forecast |
| Fresh length eval | 200 | 32 | `3200` | Variable-length test (no retraining) |
| Fresh length eval | 200 | 96 | `9600` | Variable-length test (no retraining) |

### Training Hyperparameters (`train.py`)

| Setting | Value |
| --- | --- |
| `state_dim` | `16` |
| Initial `A_bar` range | `linspace(0.2, 0.95, 16)` (via `torch.logit`) |
| `B_bar`, `C` init | `Normal(0, 0.1)` |
| `D` init | `0.0` |
| Optimizer | `Adam` (`lr = 0.01`) |
| Loss | `MSELoss` |
| Batch size | `32` |
| Epochs | `100` |
| Model init seed | `7` |
| Train shuffle seed | `42` |
| Checkpoint selection | Lowest validation MSE (epoch `72`, val MSE `0.002657`) |

## Results Summary

Learned parameters at best checkpoint (epoch `72`):
- `A_bar` range: `[0.0315, 0.8582]` (fast- and slow-decaying modes)
- `D`: `0.3875`

### One-Step-Ahead Prediction & Length Generalization

| Evaluation | SSM MSE | Persistence MSE |
| --- | ---: | ---: |
| Untouched test (`T = 64`) | `0.002983` | `0.014815` |
| Fresh length (`T = 32`) | `0.004676` | `0.013515` |
| Fresh length (`T = 96`) | `0.002116` | `0.013301` |

### 16-Step Forecasting (Context `0–31` → Targets `32–47`, 200 Test Sequences)

| Method | Aggregate MSE | Horizon `h=1` | Horizon `h=8` | Horizon `h=16` |
| --- | ---: | ---: | ---: | ---: |
| One-step SSM (observed inputs) | `0.001192` | `0.001136` | `0.001227` | `0.001221` |
| Rollout SSM (autoregressive) | `0.227303` | `0.001136` | `0.195939` | `0.452627` |
| One-step persistence | `0.014646` | `0.013878` | `0.015636` | `0.014022` |
| Multi-step persistence (`x[31]`) | `0.833066` | `0.013878` | `0.744889` | `1.662988` |

### Generated Outputs in `results/`

- `best_model.pt` — best validation checkpoint and config metadata
- `training_history.json` — per-epoch train/val losses and run metadata
- `metrics.json` — all test, length-generalization, and horizon-wise MSE values
- `loss_curve.png` — linear and log-scale train/validation MSE curves
- `test_predictions_64.png` — predictions vs. targets on 3 unseen test sequences (`T = 64`)
- `length_generalization.png` — predictions vs. targets on fresh `T = 32` and `T = 96` sequences
- `forecast_comparison.png` — context `0–31` with 16-step true future, one-step SSM, rollout SSM, and persistence
- `horizon_error_curve.png` — linear and log-scale MSE across forecast horizons `1–16`

## Key Observations & Limitations

- **Warm-up effect across lengths:** Every sequence starts from `h[-1] = 0`, causing small initial errors during steps `1–4`. That warm-up makes up a larger fraction of `T = 32` (`0.004676`) than `T = 96` (`0.002116`). After warm-up (steps `32–47`), one-step SSM MSE drops to `0.001192` (~12× better than one-step persistence).
- **One-step vs. rollout error growth:** Rollout matches one-step exactly at `h = 1` (`0.001136`), then compounds to `0.452627` at `h = 16` as prediction errors feed back into both `h[t]` and `D * x[t]`.
- **Fixed dynamics across frequencies:** Without input, a positive diagonal `A_bar` in `(0, 1)` produces only decaying exponentials. Closed-loop feedback during rollout allows oscillation, but because the learned parameters are fixed across the entire `omega` range `[0.05, 0.25]`, the rollout drifts in phase and amplitude on waves whose frequency differs from the model's effective average response.

## References

- [The Annotated S4](https://srush.github.io/annotated-s4/) — Rush and Karamcheti (SSM, discretization, recurrence, and convolution overview)
- *The Annotated S4D* — diagonal state-space parameterization background
- [PyTorch: Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html) — `nn.Module`, `DataLoader`, autograd, and optimization tutorials
- *State Space Models (SSMs) and Mamba* — Luis Serrano Academy (YouTube)
- iCog Labs SSM training guide and `SSM-room-temperature.ipynb` reference notebook
