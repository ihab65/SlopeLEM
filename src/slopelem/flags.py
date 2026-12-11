"""Diagnostic flag bitmask attached to every evaluated slip circle."""

from __future__ import annotations

from enum import IntFlag


class Flags(IntFlag):
    """Bitmask describing why a circle may have been rejected / masked."""

    OK = 0
    INVALID_INTERSECTION = 1 << 0
    OUT_OF_DOMAIN = 1 << 1
    BASE_ABOVE_GROUND = 1 << 2
    WATERTIGHT_VIOLATION = 1 << 3
    NO_BASAL_MATERIAL = 1 << 4
    NONPOSITIVE_DRIVING = 1 << 5
    LOW_M_ALPHA = 1 << 6
    NONCONVERGED = 1 << 7
    NAN = 1 << 8
