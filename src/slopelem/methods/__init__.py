"""Limit-equilibrium method registry."""

from __future__ import annotations

from .base import LEMethod, SliceTerms, prepare_terms
from .bishop import BishopMethod
from .fellenius import FelleniusMethod

_METHODS = {
    "bishop": BishopMethod(),
    "fellenius": FelleniusMethod(),
}


def get_method(method: str | LEMethod) -> LEMethod:
    if isinstance(method, str):
        try:
            return _METHODS[method.lower()]
        except KeyError as exc:
            raise ValueError(
                f"unknown method {method!r}; choose from {sorted(_METHODS)}"
            ) from exc
    return method


__all__ = [
    "LEMethod",
    "SliceTerms",
    "prepare_terms",
    "BishopMethod",
    "FelleniusMethod",
    "get_method",
]
