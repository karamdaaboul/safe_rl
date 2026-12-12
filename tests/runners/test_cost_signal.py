"""The on-policy runner's `cost_signal`: which episodic-cost estimate the constraint update sees."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from safe_rl.runners import OnPolicyRunner  # noqa: E402

NUM_ENVS, NUM_OBS, T = 2, 3, 100


class _CostEnv:
    """Env 0 pays cost 1 every step, env 1 never: per-step rate 0.5, episodic cost 0.5 * T."""

    num_envs, num_actions, device, cost_limits, max_episode_length = NUM_ENVS, 1, "cpu", [25.0], T

    def get_observations(self):
        return torch.zeros(NUM_ENVS, NUM_OBS), {"observations": {}}

    def step(self, actions):
        costs = torch.tensor([1.0, 0.0])
        return (
            torch.zeros(NUM_ENVS, NUM_OBS),
            torch.zeros(NUM_ENVS),
            torch.zeros(NUM_ENVS),
            {
                "observations": {},
                "costs": costs,
            },
        )


def _runner(log_dir=None, **runner_cfg) -> OnPolicyRunner:
    small = {"hidden_dims": [8]}
    cfg = {
        "algorithm": {"class_name": "PPOL_PID", "num_learning_epochs": 1, "num_mini_batches": 1},
        "policy": {
            "class_name": "ActorCriticCost",
            "actor_kwargs": small,
            "critic_kwargs": small,
            "cost_critic_kwargs": small,
        },
        "num_steps_per_env": 4,
        "save_interval": 1000,
        "empirical_normalization": False,
        **runner_cfg,
    }
    return OnPolicyRunner(_CostEnv(), cfg, log_dir=None if log_dir is None else str(log_dir))


def _costs_seen_by_update(runner: OnPolicyRunner) -> list:
    seen = []
    runner.alg.update = lambda current_costs=None, iteration=None: seen.append(current_costs) or {}
    runner.learn(1)
    return seen


def test_rollout_rate_is_the_rollout_cost_rate_times_the_episode_length(tmp_path):
    assert _costs_seen_by_update(_runner(tmp_path, cost_signal="rollout_rate")) == [pytest.approx([0.5 * T])]


def test_default_waits_for_finished_episodes(tmp_path):
    # No episode finishes in one 4-step rollout, so the default signal has nothing to report yet.
    assert _costs_seen_by_update(_runner(tmp_path)) == [None]


def test_unknown_cost_signal_is_rejected():
    with pytest.raises(ValueError, match="cost_signal"):
        _runner(cost_signal="critic")


def test_train_script_passes_cost_signal_through_its_runner_whitelist(tmp_path):
    import yaml

    from scripts.train.train_safety_gymnasium import load_train_cfg

    cfg = {"algorithm": {"class_name": "PPOL_PID"}, "policy": {"class_name": "ActorCriticCost"}}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump({**cfg, "runner": {"cost_signal": "rollout_rate"}}))
    assert load_train_cfg(str(path))[0]["cost_signal"] == "rollout_rate"
    path.write_text(yaml.safe_dump(cfg))
    assert load_train_cfg(str(path))[0]["cost_signal"] == "episodes"
