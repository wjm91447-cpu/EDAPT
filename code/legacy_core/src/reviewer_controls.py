"""Predeclared inference controls; never consume attack labels."""
import numpy as np


def uncalibrated_sce_position(errors, alpha_l):
    """Map the analytic SCE range [0, 2**alpha_l] to [0, 1].

    This is a fixed numerical range normalization, NOT an empirical CDF or
    an estimate of a benign tail probability. The exponent is the already
    configured training loss exponent, not selected using test performance.
    """
    alpha_l = float(alpha_l)
    if not np.isfinite(alpha_l) or alpha_l <= 0:
        raise ValueError('SCE exponent must be finite and positive')
    errors = np.asarray(errors, dtype=np.float64)
    if not np.isfinite(errors).all():
        raise ValueError('Uncalibrated residual contains a nonfinite value')
    return np.clip(errors / (2.0 ** alpha_l), 0.0, 1.0)
