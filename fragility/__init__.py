"""Fragility-state estimator for NDX and the AI-infrastructure complex.

Outputs a continuous state in [0,1] decomposed by layer -- never a binary
top-call. The package will refuse to emit a point estimate until enough
point-in-time data is wired; see ``docs/DATA_REQUIREMENTS.md``.
"""

from .aggregate import Aggregator, FragilityState, LayerScore
from .contracts import DataStore, Epistemic, Observation, Series
from .model import FragilityModel, build_registry
from .registry import Layer, Registry, Signal

__all__ = [
    "Aggregator", "FragilityState", "LayerScore",
    "DataStore", "Epistemic", "Observation", "Series",
    "FragilityModel", "build_registry",
    "Layer", "Registry", "Signal",
]
__version__ = "0.1.0"
