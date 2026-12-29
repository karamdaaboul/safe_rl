"""PID-controlled Lagrange multipliers (Stooke et al. 2020, https://arxiv.org/abs/2007.03964)."""

from __future__ import annotations

from collections import deque
from typing import Sequence


class PIDLagrangian:
    """One multiplier per cost constraint, stepped once per iteration on the measured cost.

        delta   = J_hat - d
        I       = clip(I + Ki * delta, 0, i_max)
        P       = EMA(delta)
        D       = max(0, EMA(J_hat) - EMA(J_hat) ``d_delay`` steps ago)
        lambda  = clip(Kp * P + I + Kd * D, 0, lambda_max)

    With ``i_band`` set, the integral only moves while ``|delta| <= i_band * d`` (integral separation, a
    standard PID anti-windup): a cost far above the target, such as every episode ending in a fall early in
    training, is left to the P and D terms and cannot fill the integral, which would then take hundreds of
    iterations to empty once the cost sits just under the target. ``None`` (default) integrates always.
    The band is relative to ``d``, so it cannot be combined with a zero limit.

    Costs and limits are in native units (undiscounted episodic cost). This is the update of
    ``PPOL_PID.update_lagrangian_multipliers``, including its zero initial state for both EMAs
    and the delay queue; PPOL_PID's optional ``diff_norm`` clipping to [0, 1] is left out.
    """

    def __init__(
        self,
        cost_limits: Sequence[float],
        gains: Sequence[float] = (0.1, 0.01, 0.01),
        p_ema_alpha: float = 0.95,
        d_ema_alpha: float = 0.95,
        d_delay: int = 10,
        lambda_init: float | Sequence[float] = 0.001,
        lambda_max: float = 100.0,
        i_max: float | None = None,
        i_band: float | None = None,
    ) -> None:
        self.cost_limits = [float(d) for d in cost_limits]
        self.num_costs = len(self.cost_limits)
        self.kp, self.ki, self.kd = (float(g) for g in gains)
        self.p_ema_alpha = float(p_ema_alpha)
        self.d_ema_alpha = float(d_ema_alpha)
        self.lambda_max = float(lambda_max)
        self.i_max = None if i_max is None else float(i_max)
        if i_band is not None and float(i_band) <= 0.0:
            raise ValueError(f"i_band must be positive or None; got {i_band}")
        self.i_band = None if i_band is None else float(i_band)
        if self.i_band is not None and any(d == 0.0 for d in self.cost_limits):
            # The band is relative to the target, so at a zero target it is empty: the integral would never rise.
            raise ValueError(f"i_band is relative to the cost limits and needs them non-zero; got {self.cost_limits}")
        init = [float(lambda_init)] if isinstance(lambda_init, (int, float)) else [float(x) for x in lambda_init]
        if len(init) == 1:
            init = init * self.num_costs
        if len(init) != self.num_costs:
            raise ValueError(f"{len(init)} lambda_init values for {self.num_costs} cost limits")

        self.lambdas = list(init)
        self.integral = list(init)
        self.delta_ema = [0.0] * self.num_costs
        self.cost_ema = [0.0] * self.num_costs
        self.cost_history = [deque([0.0], maxlen=int(d_delay)) for _ in range(self.num_costs)]
        # Contributions to lambda (gain included) at the last step, for logging.
        self.terms = [{"p": 0.0, "i": lam, "d": 0.0} for lam in init]
        # Whether the integral moved at the last step (always True without i_band), for logging.
        self.integrating = [True] * self.num_costs

    def step(self, costs: Sequence[float]) -> list[float]:
        """Advance every multiplier on the measured episodic ``costs`` and return them."""
        if len(costs) != self.num_costs:
            raise ValueError(f"got {len(costs)} costs for {self.num_costs} cost limits")
        for i, (cost, limit) in enumerate(zip(costs, self.cost_limits)):
            cost = float(cost)
            delta = cost - limit
            self.integrating[i] = self.i_band is None or abs(delta) <= self.i_band * limit
            if self.integrating[i]:
                self.integral[i] = max(0.0, self.integral[i] + delta * self.ki)
                if self.i_max is not None:
                    self.integral[i] = min(self.integral[i], self.i_max)
            self.delta_ema[i] = self.p_ema_alpha * self.delta_ema[i] + (1 - self.p_ema_alpha) * delta
            self.cost_ema[i] = self.d_ema_alpha * self.cost_ema[i] + (1 - self.d_ema_alpha) * cost
            rise = max(0.0, self.cost_ema[i] - self.cost_history[i][0])
            self.terms[i] = {"p": self.kp * self.delta_ema[i], "i": self.integral[i], "d": self.kd * rise}
            output = self.kp * self.delta_ema[i] + self.integral[i] + self.kd * rise
            self.lambdas[i] = min(max(0.0, output), self.lambda_max)
            self.cost_history[i].append(self.cost_ema[i])
        return list(self.lambdas)

    def state_dict(self) -> dict:
        return {
            "lambdas": list(self.lambdas),
            "integral": list(self.integral),
            "delta_ema": list(self.delta_ema),
            "cost_ema": list(self.cost_ema),
            "cost_history": [list(h) for h in self.cost_history],
            "terms": [dict(t) for t in self.terms],
        }

    def load_state_dict(self, state: dict) -> None:
        if len(state["lambdas"]) != self.num_costs:
            raise ValueError(f"PID state for {len(state['lambdas'])} constraints, expected {self.num_costs}")
        self.lambdas = list(state["lambdas"])
        self.integral = list(state["integral"])
        self.delta_ema = list(state["delta_ema"])
        self.cost_ema = list(state["cost_ema"])
        self.cost_history = [deque(h, maxlen=old.maxlen) for h, old in zip(state["cost_history"], self.cost_history)]
        self.terms = [dict(t) for t in state["terms"]]
