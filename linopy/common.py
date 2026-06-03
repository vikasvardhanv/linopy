#!/usr/bin/env python3
"""
This module contains commonly used helper functions for linopy.
"""

from __future__ import annotations

from typing import Any


def best_int(max_value: int) -> Any:
    """
    Get the minimal int dtype that can represent ``max_value``.

    This is useful to keep the memory footprint of integer label arrays
    as small as possible.

    Parameters
    ----------
    max_value : int
        The largest (non-negative) value that needs to be represented.

    Returns
    -------
    numpy dtype
        The smallest unsigned/signed numpy integer dtype that can hold
        ``max_value``.
    """
    import numpy as np

    # Iterate from the smallest to the largest integer dtype and return the
    # first one that can represent ``max_value``. Previously this used a
    # less explicit comparison that could pick an unnecessarily wide dtype.
    for t in (np.int8, np.int16, np.int32, np.int64):
        if max_value <= np.iinfo(t).max:
            return t
    return np.int64
