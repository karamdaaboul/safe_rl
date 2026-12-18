"""`gamma: auto` resolves to the REPPO reference rule gamma = 1 - 10/T."""

from __future__ import annotations

import pytest

from safe_rl.runners.registry import resolve_auto_gamma


@pytest.mark.parametrize(("horizon", "gamma"), [(1000, 0.99), (200, 0.95), (50, 0.8)])
def test_auto_gamma_follows_reference_rule(horizon: int, gamma: float) -> None:
    cfg = {"gamma": "auto"}
    assert resolve_auto_gamma(cfg, horizon) == pytest.approx(gamma)
    assert cfg["gamma"] == pytest.approx(gamma)


def test_explicit_gamma_is_left_alone() -> None:
    cfg = {"gamma": 0.97}
    assert resolve_auto_gamma(cfg, 200) is None
    assert cfg["gamma"] == 0.97


def test_auto_gamma_rejects_short_episodes() -> None:
    with pytest.raises(ValueError):
        resolve_auto_gamma({"gamma": "auto"}, 10)
