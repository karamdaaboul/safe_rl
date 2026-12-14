"""Finite-horizon observation features: remaining horizon and remaining budget."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from safe_rl.extensions.fh_cost import horizon_feature_dim, normalized_remaining_budget, normalized_remaining_horizon


def test_remaining_horizon_spans_one_to_zero() -> None:
    t = torch.tensor([0, 1, 500, 999, 1000])
    u = normalized_remaining_horizon(t, 1000).squeeze(-1)
    assert u[0] == pytest.approx(1.0)
    assert u[2] == pytest.approx(0.5)
    assert u[3] == pytest.approx(0.001)
    # u == 0 at t == T is the boundary condition that pins the undiscounted cost-to-go to zero.
    assert u[4] == pytest.approx(0.0)


def test_remaining_horizon_clamps_past_the_end() -> None:
    u = normalized_remaining_horizon(torch.tensor([1500]), 1000)
    assert float(u) == pytest.approx(0.0)


def test_remaining_horizon_shape_is_column() -> None:
    assert normalized_remaining_horizon(torch.zeros(16, dtype=torch.long), 1000).shape == (16, 1)


def test_remaining_budget_goes_negative_when_blown_and_clamps() -> None:
    spent = torch.tensor([0.0, 12.5, 25.0, 50.0, 500.0])
    b = normalized_remaining_budget(spent, 25.0).squeeze(-1)
    assert b[0] == pytest.approx(1.0)
    assert b[1] == pytest.approx(0.5)
    assert b[2] == pytest.approx(0.0)
    assert b[3] == pytest.approx(-1.0)
    assert b[4] == pytest.approx(-1.0)  # clamped, so the feature stays bounded


def test_horizon_feature_dim() -> None:
    assert horizon_feature_dim(False) == 1
    assert horizon_feature_dim(True) == 2


def test_horizon_features_reject_bad_scales() -> None:
    with pytest.raises(ValueError, match="horizon"):
        normalized_remaining_horizon(torch.zeros(2, dtype=torch.long), 0)
    with pytest.raises(ValueError, match="cost_limit"):
        normalized_remaining_budget(torch.zeros(2), 0.0)


# -- Recalibration primitives (S3) -------------------------------------------------------------
