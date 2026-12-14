"""Components shared by the frozen credit audit and online training controls."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Control:
    rewards: str
    grouping: str
    weight: float


CONTROLS = {
    "outcome": Control("none", "documents", 0.0),
    "repeat": Control("repeat", "documents", 0.0),
    "shaping": Control("all", "documents", 0.0),
    "group": Control("none", "documents", 0.5),
    "full": Control("all", "documents", 0.5),
    "exact": Control("all", "exact", 0.5),
    "horizon": Control("all", "horizon", 0.5),
}


def search_reward(mode, duplicate, novel, gain, eta_dup=0.06, eta_gain=0.08):
    if mode == "none":
        return 0.0
    if mode == "repeat":
        return -eta_dup if duplicate else 0.0
    if mode != "all":
        raise ValueError(f"Unknown reward mode {mode}")
    return -eta_dup if duplicate or novel == 0 else min(0.04, eta_gain * gain)
