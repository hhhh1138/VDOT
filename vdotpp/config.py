"""Unified OT method configuration resolver for VDOT and VDOT++."""

from typing import Any, Optional, Tuple

VALID_METHODS = ("vdotpp", "vdot", "custom")
DEFAULT_VDOTPP_TAU: Tuple[float, float] = (0.1, 10.0)


def _get_field(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    if hasattr(config, "get"):
        try:
            return config.get(key, default)
        except TypeError:
            pass
    return getattr(config, key, default)


def _set_field(config: Any, key: str, value: Any) -> None:
    if isinstance(config, dict):
        config[key] = value
    else:
        setattr(config, key, value)


def normalize_method_name(method: Optional[str]) -> str:
    if method is None:
        return "vdotpp"
    normalized = str(method).strip().lower()
    if normalized in ("vdot++", "vdot_pp", "vdot-pp"):
        normalized = "vdotpp"
    if normalized not in VALID_METHODS:
        raise ValueError(
            f"Unsupported method '{method}'. Expected one of: {', '.join(VALID_METHODS)}."
        )
    return normalized


def parse_ot_tau(ot_tau: Any) -> Optional[Any]:
    if ot_tau is None:
        return None
    if hasattr(ot_tau, "__len__") and not isinstance(ot_tau, (str, bytes)):
        if len(ot_tau) != 2:
            raise ValueError(f"ot_tau sequence must have length 2, got {len(ot_tau)}.")
        return (float(ot_tau[0]), float(ot_tau[1]))
    return float(ot_tau)


def resolve_ot_method(config: Any, method_override: Optional[str] = None) -> Tuple[str, str, Optional[Any]]:
    """Resolve `method` into `(method, ot_cost_type, ot_tau)` and mutate `config` in place.

    - `method: "vdotpp"` -> asymmetric unbalanced OT (`ot_tau=(0.1, 10.0)` unless explicitly set) + `l1` ground cost.
    - `method: "vdot"`   -> balanced OT (`ot_tau=None`, `ot_tau_schedule=False`) + squared `l2` ground cost.
    - `method: "custom"` -> preserve explicit `ot_cost_type` and `ot_tau` verbatim (for ablations).
    """
    raw_method = method_override if method_override is not None else _get_field(config, "method", "vdotpp")
    method = normalize_method_name(raw_method)
    _set_field(config, "method", method)

    if method == "vdot":
        cost_type = "l2"
        tau_cfg = None
        tau_parsed = None
        _set_field(config, "ot_cost_type", cost_type)
        _set_field(config, "ot_tau", tau_cfg)
        if _get_field(config, "ot_tau_schedule", False):
            _set_field(config, "ot_tau_schedule", False)
    elif method == "vdotpp":
        cost_type = "l1"
        raw_tau = _get_field(config, "ot_tau", None)
        if raw_tau is None:
            tau_cfg = list(DEFAULT_VDOTPP_TAU)
            tau_parsed = DEFAULT_VDOTPP_TAU
        else:
            tau_parsed = parse_ot_tau(raw_tau)
            tau_cfg = list(tau_parsed) if isinstance(tau_parsed, tuple) else tau_parsed
        _set_field(config, "ot_cost_type", cost_type)
        _set_field(config, "ot_tau", tau_cfg)
    else:
        cost_type = str(_get_field(config, "ot_cost_type", "l1")).lower()
        raw_tau = _get_field(config, "ot_tau", None)
        tau_parsed = parse_ot_tau(raw_tau)

    return method, cost_type, tau_parsed
