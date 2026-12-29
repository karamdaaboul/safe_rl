"""`gamma: auto`, the reward normaliser's logged scale, and the bench's tail-stat parsing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from safe_rl.modules import RewardNormalization  # noqa: E402
from safe_rl.runners.registry import resolve_auto_gamma  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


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


def test_reward_normalizer_divides_by_its_logged_scale() -> None:
    rn = RewardNormalization(gamma=0.99, g_max=10.0)
    gen = torch.Generator().manual_seed(0)
    for _ in range(50):
        rn.update(torch.rand(8, generator=gen) * 3.0, torch.zeros(8))
    rewards = torch.rand(8, generator=gen)
    assert torch.equal(rn(rewards), rewards / rn.denominator())
    assert rn.denominator().item() > 0.0


def test_bench_parses_tail_stats_with_prefix(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("run_crax_bench", REPO / "scripts/bench/run_crax_bench.py")
    bench = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench  # @dataclass resolves its module through sys.modules
    try:
        spec.loader.exec_module(bench)
    finally:
        sys.modules.pop(spec.name, None)
    log = tmp_path / "eval_stochastic.log"
    log.write_text(
        "Mean reward: 30.500\nMean cost: 27.250\n"
        "n=128 reward 30.50+-1.00 | cost mean 27.25 med 20.00 p90 61.00 p95 70.00 "
        "CVaR0.5 48.00 CVaR0.9 77.50 | over-budget 43.8%\n"
    )
    out = bench.parse_eval(log, prefix="stoch_")
    assert out == pytest.approx(
        {
            "stoch_reward": 30.5,
            "stoch_cost": 27.25,
            "stoch_cost_p90": 61.0,
            "stoch_cost_cvar_0.9": 77.5,
            "stoch_budget_exceedance_rate": 0.438,
        }
    )
    assert bench.eval_log_name("deterministic") == "eval.log"
    assert bench.eval_log_name("stochastic") == "eval_stochastic.log"
