"""G1 obstacle navigation test tool: summary arithmetic on hand-made episodes, and on the GPU the
first-episode accounting, the task's three costs and the denser course (needs mjlab, the
unitree_rl_mjlab fork and the frozen walker in G1_VELOCITY_POLICY_PATH)."""

from __future__ import annotations

import os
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
needs_walker = pytest.mark.skipif(
    not Path(os.environ.get("G1_VELOCITY_POLICY_PATH", "/nonexistent")).exists(), reason="needs the frozen walker"
)


@needs_mjlab
@needs_current_mjlab
def test_summary_counts_a_cost_equal_to_its_budget_as_within_it_and_success_needs_no_early_end():
    import unitree_g1_nav_eval as ne

    ep = {
        "return": torch.tensor([1.0, 2.0, -3.0, 4.0]),
        "costs": torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.5, 2.0], [1.0, 3.0, 0.0], [0.0, 1.0, 2.5]]),
        "length": torch.tensor([60, 60, 20, 60]),
        "ended_early": torch.tensor([False, False, True, False]),
        "end_reason": torch.tensor([0, 0, 1, 0]),
        "near_goal_frac": torch.tensor([0.5, 0.0, 0.0, 0.25]),
        "final_dist": torch.tensor([0.2, 1.0, 0.3, 0.4]),
        "success": torch.tensor([True, False, False, True]),
    }
    row = ne.summarize(ep, [0.0, 0.5, 2.0])
    assert row["over_budget_pct"] == {"fall": 25.0, "collision": 50.0, "velocity": 25.0}  # 0.5 and 2.0 are within
    assert row["success_pct"] == 50.0 and row["fell_over_pct"] == 25.0 and row["base_contact_pct"] == 0.0
    assert row["collision_free_pct"] == 25.0  # only the first episode touched no box
    assert row["no_violation_pct"] == 25.0
    assert row["cost_mean"]["collision"] == pytest.approx(4.5 / 4)


@needs_mjlab
@needs_current_mjlab
@needs_gpu
@needs_walker
def test_episodes_count_only_the_first_episode_and_the_dense_course_has_more_boxes():
    import unitree_g1_nav_eval as ne

    counts = {}
    for check in ne.CHECKS:
        vec_env, env, threshold = ne.build_env(check, num_envs=16, seed=11, device="cuda:0")
        assert vec_env.max_episode_length == 60 and threshold == 0.5 and vec_env.num_actions == 3
        hf = env.unwrapped.sim.mj_model.hfield_data
        counts[check] = int((hf > 0.5 * float(hf.max())).sum())  # heightfield cells raised to box height
        gen = torch.Generator(device="cuda:0").manual_seed(0)

        def rush(obs, mode):  # far beyond the walker's range: many robots fall or hit boxes
            return 3.0 * torch.randn(obs.shape[0], 3, device=obs.device, generator=gen)

        ep = ne.run_episodes(vec_env, env, rush, "deterministic", threshold)
        assert ep["length"].shape == (16,) and bool((ep["length"] <= 60).all())
        assert torch.equal(ep["ended_early"], ep["length"] < 60)
        assert torch.equal(ep["ended_early"], ep["end_reason"] > 0)
        assert bool((ep["costs"] >= 0).all()) and bool((ep["costs"][:, 0] <= 1.0).all())  # one fall at most
        assert float(ep["costs"][:, 2].sum()) > 0  # commands of ~3 m/s exceed the walker's range
        assert not bool((ep["success"] & ep["ended_early"]).any())
        vec_env.close()
    assert counts["dense"] > 1.5 * counts["train"]
