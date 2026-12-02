"""Unit-only conversion of frozen WB-domain observation scales."""
import numpy as np
from highlight_joint_boundary import Calibration


def calibration_for_wb(calibration, reference_wb, case_wb):
    reference = np.asarray(reference_wb, dtype=np.float64)
    target = np.asarray(case_wb, dtype=np.float64)
    scale = np.asarray(calibration.observation_scale, dtype=np.float64)
    if any(a.shape != (3,) or not np.isfinite(a).all() or np.any(a <= 0)
           for a in (reference, target, scale)):
        raise ValueError('observation scale and both white balances must be positive finite triples')
    return Calibration(scale * target / reference, calibration.prior_scale,
                       calibration.edge_scale, calibration.gain_scale,
                       calibration.source)
