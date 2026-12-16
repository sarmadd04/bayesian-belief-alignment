from __future__ import annotations

from typing import Any

from belief_geometry.experiments.base import Experiment
from belief_geometry.experiments.e1_optimality import Optimality
from belief_geometry.experiments.e2_posterior import Posterior
from belief_geometry.experiments.e3_alignment import Alignment
from belief_geometry.experiments.e4_development import Development
from belief_geometry.experiments.e5_stress import Stress
from belief_geometry.experiments.e6_fusion import Fusion
from belief_geometry.experiments.e7_editing import Editing
from belief_geometry.experiments.e8_real_encoders import RealEncoders
from belief_geometry.experiments.e9_necessity import Necessity
from belief_geometry.experiments.e10_memory import Memory

EXPERIMENTS: dict[str, Experiment[Any]] = {
    experiment.name: experiment
    for experiment in (
        Optimality(),
        Posterior(),
        Alignment(),
        Development(),
        Stress(),
        Fusion(),
        Editing(),
        RealEncoders(),
        Necessity(),
        Memory(),
    )
}
