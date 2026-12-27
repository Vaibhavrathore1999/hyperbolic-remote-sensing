"""GEOMETRY=hyperbolic (HypCD as released) or GEOMETRY=flat (its exact c -> 0 limit)."""
import os
GEOMETRY = os.environ.get('GEOMETRY', 'hyperbolic')
assert GEOMETRY in ('hyperbolic', 'flat'), GEOMETRY


def is_flat():
    return GEOMETRY == 'flat'
