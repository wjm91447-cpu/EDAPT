"""Linear quantiles and exact single-deletion counts (Theorem 1)."""
import numpy as np


def _interpolate(left, right, fraction):
    # Use the same float64 interpolation as numpy.quantile(method="linear").
    # A weighted sum can round differently when a score equals the cutoff.
    return float(np.quantile([left, right], fraction, method="linear"))


def linear_quantile_sorted(r_sorted, q):
    h = (len(r_sorted) - 1) * q
    j = int(np.floor(h))
    if j == len(r_sorted) - 1:
        return float(r_sorted[j])
    return _interpolate(r_sorted[j], r_sorted[j + 1], h - j)


def deletion_sensitivity_exact(ref, scores, q):
    """Return the sensitive mask, flip counts, full cutoff and two extremes."""
    r = np.asarray(ref, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    q = float(q)
    if (r.ndim != 1 or len(r) < 2 or s.ndim != 1 or not 0 <= q <= 1
            or not np.isfinite(r).all() or not np.isfinite(s).all()):
        raise ValueError("Require finite vectors, at least two references and q in [0,1]")
    r = np.sort(r)
    m = len(r)
    tau = linear_quantile_sorted(r, q)
    base = s >= tau
    h = (m - 2) * q
    j = int(np.floor(h))

    def cutoff(rank):
        # A retained rank at or above the deleted index shifts one place.
        lo = r[j + int(rank <= j)]
        if j == m - 2:
            return float(lo)
        return _interpolate(lo, r[j + 1 + int(rank <= j + 1)], h - j)

    # Deleting a minimum gives the highest cutoff, a maximum the lowest.
    groups = [(cutoff(0), j + 1), (cutoff(j + 1), 1)]
    if j + 2 < m:
        groups.append((cutoff(m - 1), m - j - 2))
    high, low = groups[0][0], groups[-1][0]
    counts = np.zeros(s.size, dtype=np.int64)
    for limit, weight in groups:
        counts += weight * ((s >= limit) != base)
    return (s >= low) & (s < high), counts, tau, low, high
