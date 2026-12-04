"""JSON-safe conversion: numpy scalars to Python, tuples to lists, and NaN/Infinity to null (strict JSON has no such numbers)."""
import math

import numpy as np


def clean(o, nd=4):
    if isinstance(o, dict):
        return {str(k): clean(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v, nd) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return round(float(o), nd) if math.isfinite(float(o)) else None
    return o
