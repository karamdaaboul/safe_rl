"""Training and evaluation must route every exported algorithm consistently."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from safe_rl import algorithms  # noqa: E402
from safe_rl.runners import OnPolicyRunner  # noqa: E402
from safe_rl.runners.registry import OFF_POLICY_ALGORITHMS, ON_POLICY_TRAINING_TYPES, resolve_class  # noqa: E402
from scripts.eval.eval_safety_gymnasium import load_train_cfg as load_eval_cfg  # noqa: E402
from scripts.train.train_safety_gymnasium import load_train_cfg  # noqa: E402


def test_every_exported_algorithm_has_exactly_one_runner():
    on_policy = set(ON_POLICY_TRAINING_TYPES)
    assert not on_policy & OFF_POLICY_ALGORITHMS
    assert on_policy | OFF_POLICY_ALGORITHMS == set(algorithms.__all__)


@pytest.mark.parametrize("algorithm", sorted(OFF_POLICY_ALGORITHMS))
def test_off_policy_configs_route_without_an_explicit_runner(tmp_path, algorithm):
    path = tmp_path / "agent.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "algorithm": {"class_name": algorithm},
                "policy": {"class_name": "SACActorCritic"},
                "runner": {"max_size": 128, "num_steps_per_env": 3},
            }
        )
    )
    train_cfg, _, _, runner_name, _ = load_train_cfg(str(path))
    eval_cfg = load_eval_cfg(str(path))
    assert runner_name == "OffPolicyRunner"
    for cfg in (train_cfg, eval_cfg):
        assert cfg["runner"]["max_size"] == 128
        assert cfg["runner"]["num_steps_per_env"] == 3


@pytest.mark.parametrize(
    "algorithm", ["PPO", "P3O", "PPOL_PID", "RCPPO", "CUP", "CPO", "PCPO", "PCRPO", "FPPO", "FOCOPS"]
)
def test_on_policy_runner_builds_the_configured_algorithm(algorithm):
    safe = algorithm != "PPO"
    policy_name = "ActorCriticCost" if safe else "ActorCritic"
    if algorithm == "RCPPO":
        policy_name = "ActorCriticReachQ"
    env = SimpleNamespace(
        num_envs=2,
        num_actions=1,
        device="cpu",
        cost_limits=[25.0],
        get_observations=lambda: (torch.zeros(2, 3), {"observations": {}}),
    )
    cfg = {
        "algorithm": {"class_name": algorithm, "num_learning_epochs": 1, "num_mini_batches": 1},
        "policy": {
            "class_name": policy_name,
            "actor_kwargs": {"hidden_dims": [8]},
            "critic_kwargs": {"hidden_dims": [8]},
        },
        "num_steps_per_env": 2,
        "save_interval": 1,
        "empirical_normalization": False,
    }
    if safe:
        cfg["policy"]["cost_critic_kwargs"] = {"hidden_dims": [8]}
    runner = OnPolicyRunner(env, cfg)
    assert type(runner.alg) is getattr(algorithms, algorithm)
    assert runner.training_type == ("saferl" if safe else "rl")
    assert runner.alg.storage is not None


@pytest.mark.parametrize("name", ["MissingPolicy", "actor", "__import__('os').getcwd()"])
def test_class_lookup_rejects_unknown_names_and_expressions(name):
    with pytest.raises(ValueError, match="Unknown policy class_name"):
        resolve_class("safe_rl.models", name, "policy")
