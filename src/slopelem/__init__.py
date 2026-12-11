"""slopelem - vectorized limit-equilibrium slope stability engine."""

from __future__ import annotations

from .flags import Flags
from .hydraulics import WaterTable
from .methods import BishopMethod, FelleniusMethod, LEMethod
from .model import BuiltSlope, SlopeModel
from .params import ParamSpace
from .results import AnalysisResult, SearchConfig, SearchResult

__all__ = [
    "AnalysisResult",
    "BishopMethod",
    "BuiltSlope",
    "FelleniusMethod",
    "Flags",
    "LEMethod",
    "ParamSpace",
    "SearchConfig",
    "SearchResult",
    "SlopeModel",
    "WaterTable",
]

__version__ = "0.1.0"
