"""``RolloutStorage`` plus per-step costs, for algorithms with action-value cost critics (Safe-REPPO).

``RolloutStorageCMDP`` serves the GAE / state-value algorithms and is left alone. This class keeps
every ``RolloutStorage`` buffer (next observations and truncation flags included) and adds, per
constraint: the (scaled) cost, the cost critic's value at the stored action, and its lambda-target.
"""

from __future__ import annotations

import torch

from safe_rl.storage.rollout_storage import RolloutStorage


class RolloutStorageWithCosts(RolloutStorage):
    class Transition(RolloutStorage.Transition):
        def __init__(self):
            super().__init__()
            self.costs = None
            self.cost_values = None

    def __init__(self, *args, num_costs: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_costs = int(num_costs)
        shape = (self.num_transitions_per_env, self.num_envs, self.num_costs)
        self.costs = torch.zeros(*shape, device=self.device)
        self.cost_values = torch.zeros(*shape, device=self.device)
        self.cost_returns = torch.zeros(*shape, device=self.device)

    def add_transitions(self, transition: Transition):
        step = self.step
        super().add_transitions(transition)
        self.costs[step].copy_(transition.costs.view(self.num_envs, self.num_costs))
        if transition.cost_values is not None:
            self.cost_values[step].copy_(transition.cost_values.view(self.num_envs, self.num_costs))
