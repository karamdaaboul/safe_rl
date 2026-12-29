"""Unitree G1 held-out test: per-episode accounting (first episode only, strict budget, falls) on the GPU, and the
summary arithmetic on hand-made episodes (needs mjlab and unitree_rl_mjlab for the GPU part)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from tests.conftest import MJLAB_TOO_OLD_REASON, has_module, mjlab_too_old

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

needs_mjlab = pytest.mark.skipif(not has_module("mjlab") or not has_module("src.envs"), reason="needs mjlab + fork")
needs_current_mjlab = pytest.mark.skipif(mjlab_too_old(), reason=MJLAB_TOO_OLD_REASON)
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@needs_mjlab
@needs_current_mjlab
def test_summary_counts_a_cost_equal_to_the_budget_as_within_it():
    import unitree_g1_eval as ue

    ep = {
        "return": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "cost": torch.tensor([0.0, 5.0, 6.0, 9.0]),
        "cost_terms": torch.tensor([[0, 0, 0, 0], [0, 0, 5, 0], [1, 0, 5, 0], [0, 0, 8, 1.0]]),
        "length": torch.tensor([1000, 1000, 400, 1000]),
        "ended_early": torch.tensor([False, False, True, False]),
        "speed_err": torch.tensor([0.1, 0.2, 0.3, 0.4]),
        "yaw_err": torch.zeros(4),
    }
    row = ue.summarize(ep, budget=6.0)
    assert row["over_budget_pct"] == 25.0  # only the 9: a cost of exactly 6 is within the budget
    assert row["excess_mean"] == pytest.approx(3.0 / 4)
    assert row["early_end_pct"] == 25.0 and 25.0 < row["early_end_upper95_pct"] < 100.0
    assert row["cost_by_limit"]["foot_impact"] == pytest.approx(18 / 4)
    assert "over_budget_pct" not in ue.summarize(ep, budget=None)
    assert ue.wilson_upper(0, 512) == pytest.approx(0.0074, abs=2e-4)  # zero events: still an upper bound


@needs_mjlab
@needs_current_mjlab
@needs_gpu
def test_episodes_count_only_the_first_episode_and_flag_falls():
    import unitree_g1_eval as ue

    # Unitree's play setup (no pushes). Big random actions topple the G1 within the first seconds, so every env
    # must end early, once, with its first episode's own length and cost.
    vec_env, env = ue.build_env("Unitree-G1-Flat", "play", num_envs=8, seed=11, cost_limit=60.0, device="cuda:0")
    gen = torch.Generator(device="cuda:0").manual_seed(0)

    def flail(obs, mode):
        return 3.0 * torch.randn(obs.shape[0], vec_env.num_actions, device=obs.device, generator=gen)

    ep = ue.run_episodes(vec_env, env, flail, "deterministic")
    assert ep["length"].shape == (8,)
    assert bool(ep["ended_early"].all()) and bool((ep["length"] < 1000).all())
    assert torch.equal(ep["ended_early"], ep["length"] < 1000)
    assert bool(torch.isfinite(ep["return"]).all()) and bool(torch.isfinite(ep["speed_err"]).all())
    assert bool((ep["cost"] <= ep["length"].float()).all()) and bool((ep["cost"] >= 0).all())
    assert bool((ep["cost_terms"].sum(1) >= ep["cost"]).all())  # a step breaking two limits counts once
    assert float(ep["cost_terms"][:, 3].sum()) > 0  # toppling trips the near-fall limit
    vec_env.close()


@needs_mjlab
@needs_current_mjlab
def test_push_checks_scale_strength_and_frequency_without_changing_a_fresh_config():
    import unitree_g1_eval as ge

    for _ in range(2):  # applied twice to fresh configs: the scaling must not compound
        cfg = ge.load_env_cfg("Unitree-G1-Flat", play=False)
        ge.scale_pushes(cfg, *ge.PUSH_CHECKS["push20"])
        term = cfg.events["push_robot"]
        assert term.params["velocity_range"]["x"] == (-1.0, 1.0)
        assert term.params["velocity_range"]["roll"] == pytest.approx((-1.04, 1.04))
        assert tuple(term.interval_range_s) == (2.5, 3.0)
    fresh = ge.load_env_cfg("Unitree-G1-Flat", play=False).events["push_robot"]
    assert fresh.params["velocity_range"]["x"] == (-0.5, 0.5) and tuple(fresh.interval_range_s) == (5.0, 6.0)
