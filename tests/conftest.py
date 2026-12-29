from __future__ import annotations

import importlib
import importlib.util


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def mjlab_too_old() -> bool:
    """True if mjlab is installed without ``XmlActuatorCfg``, which the unitree_rl_mjlab fork imports.

    Only that missing name counts: any other import problem is left to fail in the test itself.
    """
    if not has_module("mjlab") or not has_module("mjlab.actuator.xml_actuator"):
        return False
    return not hasattr(importlib.import_module("mjlab.actuator.xml_actuator"), "XmlActuatorCfg")


MJLAB_TOO_OLD_REASON = "installed mjlab has no XmlActuatorCfg, which the unitree_rl_mjlab fork imports"
