"""Historical import path; active implementation is humanoid_reciprocal_skin_v1."""
import sys
from . import humanoid_reciprocal_skin_v1 as _implementation
sys.modules[__name__] = _implementation
