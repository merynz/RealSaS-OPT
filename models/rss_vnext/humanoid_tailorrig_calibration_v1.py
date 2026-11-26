"""Historical import alias for archived training recipes."""
import sys
from . import humanoid_production_calibration_v1 as _implementation
_implementation.HumanoidTailorRigCalibrationV1 = _implementation.HumanoidProductionCalibrationV1
sys.modules[__name__] = _implementation
