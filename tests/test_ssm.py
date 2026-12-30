"""Unit tests for data.py, model.py, and evaluate.py.

Run from the repository root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

# Allow importing project modules regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data import (
    AMPLITUDE_RANGE,
    DEFAULT_SEQ_LEN,
    SPLIT_CONFIG,
    assert_target_shift,
    generate_sine_split,
    generate_splits,
)
from evaluate import autoregressive_rollout, one_step_forecast
from model import DiagonalSSM


class TestSineData(unittest.TestCase):
    def test_split_counts_shapes_and_shift(self) -> None:
        splits = generate_splits()
        self.assertEqual(set(splits.keys()), {"train", "val", "test"})

        for name, (x, y) in splits.items():
            expected_n = SPLIT_CONFIG[name]["num_sequences"]
            self.assertEqual(x.shape, (expected_n, DEFAULT_SEQ_LEN))
            self.assertEqual(y.shape, (expected_n, DEFAULT_SEQ_LEN))
            assert_target_shift(x, y)
            self.assertTrue(torch.isfinite(x).all())
            self.assertTrue(torch.isfinite(y).all())
            self.assertLessEqual(x.abs().max().item(), AMPLITUDE_RANGE[1])
            self.assertLessEqual(y.abs().max().item(), AMPLITUDE_RANGE[1])

    def test_reproducibility_and_independence(self) -> None:
        x1, y1 = generate_sine_split(50, seq_len=64, seed=42)
        x2, y2 = generate_sine_split(50, seq_len=64, seed=42)
        x3, _ = generate_sine_split(50, seq_len=64, seed=123)

        self.assertTrue(torch.equal(x1, x2))
        self.assertTrue(torch.equal(y1, y2))
        self.assertFalse(torch.equal(x1, x3))

    def test_variable_lengths(self) -> None:
        for seq_len in (32, 64, 96):
            x, y = generate_sine_split(10, seq_len=seq_len, seed=7)
            self.assertEqual(x.shape, (10, seq_len))
            self.assertEqual(y.shape, (10, seq_len))
            assert_target_shift(x, y)


class TestDiagonalSSM(unittest.TestCase):
    def test_pulse_check_scalar(self) -> None:
        """Spec sanity check: state=0, A_bar=0.5, B_bar=0.5, C=1, D=0, x=[1, 0, 0]."""
        model = DiagonalSSM(state_dim=1)
        with torch.no_grad():
            model.theta.fill_(0.0)  # sigmoid(0) = 0.5
            model.B_bar.fill_(0.5)
            model.C.fill_(1.0)
            model.D.fill_(0.0)

        x = torch.tensor([[1.0, 0.0, 0.0]])  # [1, 3]
        h = model.init_state(batch_size=1)
        states = []
        outputs = []
        for t in range(x.shape[1]):
            y_t, h = model.step(x[:, t], h)
            states.append(h.squeeze(0).squeeze(0).item())
            outputs.append(y_t.squeeze(0).item())

        expected = [0.5, 0.25, 0.125]
        self.assertTrue(torch.allclose(torch.tensor(states), torch.tensor(expected)))
        self.assertTrue(torch.allclose(torch.tensor(outputs), torch.tensor(expected)))

        # Verify forward() matches the step-by-step output
        preds = model(x)
        self.assertTrue(torch.allclose(preds, torch.tensor([expected])))

    def test_pulse_check_16dim(self) -> None:
        """Every component in the 16-dim state should decay geometrically: [0.5, 0.25, 0.125]."""
        model = DiagonalSSM(state_dim=16)
        with torch.no_grad():
            model.theta.fill_(0.0)  # sigmoid(0) = 0.5 for all 16 components
            model.B_bar.fill_(0.5)
            model.C.fill_(1.0 / 16.0)  # average readout -> matches scalar pulse
            model.D.fill_(0.0)

        x = torch.tensor([[1.0, 0.0, 0.0]])
        h = model.init_state(batch_size=1)
        for expected_val in (0.5, 0.25, 0.125):
            y_t, h = model.step(x[:, 0] if expected_val == 0.5 else torch.zeros(1), h)
            self.assertTrue(torch.allclose(h, torch.full((1, 16), expected_val)))
            self.assertAlmostEqual(y_t.item(), expected_val, places=6)

    def test_retention_bounds(self) -> None:
        model = DiagonalSSM(state_dim=16)
        a_bar = model.A_bar
        self.assertEqual(a_bar.shape, (16,))
        self.assertTrue((a_bar > 0.0).all())
        self.assertTrue((a_bar < 1.0).all())

        # Check stability under large negative and positive theta values
        with torch.no_grad():
            model.theta.copy_(torch.linspace(-10.0, 10.0, 16))
        a_bar_extreme = model.A_bar
        self.assertTrue((a_bar_extreme > 0.0).all())
        self.assertTrue((a_bar_extreme < 1.0).all())

    def test_variable_length_shapes(self) -> None:
        model = DiagonalSSM(state_dim=16)
        for seq_len in (32, 64, 96):
            x = torch.randn(5, seq_len)
            preds, h_final = model(x, return_state=True)
            self.assertEqual(preds.shape, (5, seq_len))
            self.assertEqual(h_final.shape, (5, 16))
            self.assertTrue(torch.isfinite(preds).all())
            self.assertTrue(torch.isfinite(h_final).all())

    def test_zero_state_independence(self) -> None:
        model = DiagonalSSM(state_dim=16)
        seq_a = torch.randn(1, 32) * 100.0  # extreme values to expose any state leak
        seq_b = torch.randn(1, 32)

        batched = torch.cat([seq_a, seq_b], dim=0)
        preds_batched = model(batched)
        preds_b_alone = model(seq_b)
        self.assertTrue(torch.allclose(preds_batched[1:2], preds_b_alone, atol=1e-6))

        # Running twice resets state to zero each time
        preds_b_repeat = model(seq_b)
        self.assertTrue(torch.equal(preds_b_alone, preds_b_repeat))

    def test_state_continuity(self) -> None:
        """Splitting a sequence and passing h32 must match running it in one pass."""
        model = DiagonalSSM(state_dim=16)
        x = torch.randn(4, 48)
        full_preds, full_h = model(x, return_state=True)

        first_preds, h32 = model(x[:, :32], return_state=True)
        second_preds, second_h = model(x[:, 32:], h0=h32, return_state=True)
        combined = torch.cat([first_preds, second_preds], dim=1)

        self.assertTrue(torch.allclose(combined, full_preds, atol=1e-6))
        self.assertTrue(torch.allclose(second_h, full_h, atol=1e-6))

    def test_parameter_count_and_gradients(self) -> None:
        model = DiagonalSSM(state_dim=16)
        # theta (16) + B_bar (16) + C (16) + D (1) = 49
        self.assertEqual(sum(p.numel() for p in model.parameters()), 49)

        x, y = generate_sine_split(8, seq_len=64, seed=42)
        preds = model(x)
        loss = F.mse_loss(preds, y)
        self.assertTrue(torch.isfinite(loss))

        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad for {name}")

    def test_empty_sequence_raises(self) -> None:
        model = DiagonalSSM(state_dim=16)
        with self.assertRaises(ValueError):
            model(torch.empty(2, 0))

    def test_direct_skip_d_sanity_check(self) -> None:
        """With B_bar = 0 and C = 0, output should equal D * x exactly."""
        model = DiagonalSSM(state_dim=16)
        with torch.no_grad():
            model.B_bar.zero_()
            model.C.zero_()
            model.D.fill_(2.0)

        x = torch.randn(4, 16)
        self.assertTrue(torch.allclose(model(x), 2.0 * x))


class TestRolloutIntegrity(unittest.TestCase):
    def test_rollout_shape_and_horizon_one_matches_one_step(self) -> None:
        model = DiagonalSSM(state_dim=16)
        model.eval()
        x_full, _ = generate_sine_split(6, seq_len=64, seed=999)
        context = x_full[:, :32]

        rollout = autoregressive_rollout(model, context, horizon=16)
        one_step = one_step_forecast(model, x_full, context_len=32, horizon=16)

        self.assertEqual(rollout.shape, (6, 16))
        self.assertEqual(one_step.shape, (6, 16))
        self.assertTrue(torch.isfinite(rollout).all())
        # At horizon 1 (index 32), both methods have seen the exact same context 0..31.
        self.assertTrue(torch.allclose(rollout[:, 0], one_step[:, 0], atol=1e-6))

    def test_rollout_has_no_future_leakage(self) -> None:
        model = DiagonalSSM(state_dim=16)
        model.eval()
        x_a, _ = generate_sine_split(4, seq_len=64, seed=999)
        x_b = x_a.clone()
        x_b[:, 32:] = 9999.0  # Corrupt the future completely

        # Rollout receives only indices 0..31, so future changes cannot affect it.
        rollout_a = autoregressive_rollout(model, x_a[:, :32], horizon=16)
        rollout_b = autoregressive_rollout(model, x_b[:, :32], horizon=16)
        self.assertTrue(torch.equal(rollout_a, rollout_b))

    def test_rollout_preserves_state_equivalently_to_full_rerun(self) -> None:
        """Carrying hidden state h must match rerunning on [context, rollout[:-1]]."""
        model = DiagonalSSM(state_dim=16)
        model.eval()
        x_full, _ = generate_sine_split(5, seq_len=64, seed=123)
        context = x_full[:, :32]

        rollout = autoregressive_rollout(model, context, horizon=16)
        synthetic_inputs = torch.cat([context, rollout[:, :-1]], dim=1)  # length 47
        with torch.no_grad():
            rerun_preds = model(synthetic_inputs)[:, 31:]  # indices 31..46 predict 32..47

        self.assertEqual(rerun_preds.shape, (5, 16))
        self.assertTrue(torch.allclose(rollout, rerun_preds, atol=1e-6))

        # Confirm resetting state to zero at step 32 would NOT match
        with torch.no_grad():
            reset_preds = model(rollout[:, :-1])  # starts from zero state instead of h[31]
        self.assertFalse(torch.allclose(rollout[:, 1:], reset_preds, atol=1e-4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
