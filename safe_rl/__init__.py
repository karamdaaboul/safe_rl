"""Safe reinforcement learning in PyTorch, structured after rsl_rl.

Subpackages:

- ``algorithms``: learning algorithms (PPO and its constrained variants, CPO/PCRPO/FPPO, SAC family).
- ``env``: the ``VecEnv`` interface, the env-id registry and simulator adapters.
- ``extensions``: add-ons for the algorithms (RND, CBF safety filter, cost recalibration).
- ``models``: actors, critics and actor-critics.
- ``modules``: building blocks (MLP, SimbaV2, RNN memory, normalizers).
- ``runners``: on-/off-policy training loops.
- ``storage``: rollout and replay buffers.
- ``utils``: logging, seeding and evaluation helpers.
"""

from safe_rl import _compat

_compat.install()

__version__ = "2.1.0"
