"""Qubit frequency from continuous-wave two-tone spectroscopy.

Model, fit jointly to Re and Im:
    z(f) = B + exp(i*theta) * (a + b*eps) / (1 + eps**2),   eps = 2 (f - f0) / gamma
a is the symmetric (Lorentzian) part, b the antisymmetric (peak-then-dip) part.

A fit is kept only if:
    dBIC >= MIN_DBIC          a resonance is clearly present (pure noise gives < 2)
    gamma >= 3 freq steps     not a single-point spike
    f0 >= 1 gamma from edges  feature not cut off by the sweep
    f0_err <= 0.2 gamma       f0 well determined
"""
import warnings

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import least_squares

MIN_DBIC = 50.0


def _model(p, f):
    f0, gamma, Br, Bi, theta, a, b = p
    eps = 2 * (f - f0) / gamma
    return Br + 1j * Bi + np.exp(1j * theta) * (a + b * eps) / (1 + eps**2)


def _fit_one(f, z):
    resid = lambda p: np.concatenate([(_model(p, f) - z).real, (_model(p, f) - z).imag])
    B, df = np.median(z), np.median(np.diff(f))
    lo = [f[0], df] + [-np.inf] * 5
    hi = [f[-1], f[-1] - f[0]] + [np.inf] * 5
    best = None
    for w in (3, 10, 30):                                   # starting widths, in points
        k = np.argmax(uniform_filter1d(np.abs(z - B), w))
        d = np.mean(z[max(0, k - w):k + w + 1]) - B         # local deviation -> IQ direction
        for b0 in (0, abs(d), -abs(d)):
            p0 = [f[k], w * df, B.real, B.imag, np.angle(d), abs(d), b0]
            r = least_squares(resid, p0, bounds=(lo, hi))
            if best is None or r.cost < best.cost:
                best = r
    p, res = best.x, best.fun
    n, ss = len(res), best.fun @ best.fun
    f0, gamma = p[0], p[1]
    f0_err = np.sqrt(np.linalg.pinv(best.jac.T @ best.jac)[0, 0] * ss / (n - 7))
    dbic = n * np.log(np.sum(np.abs(z - z.mean()) ** 2) / ss) - 5 * np.log(n)
    good = (dbic >= MIN_DBIC and gamma >= 3 * df and f0_err <= 0.2 * gamma
            and f[0] + gamma <= f0 <= f[-1] - gamma)
    return f0, f0_err, gamma, dbic, good


def cw_fit(freq, signal):
    """Fit one CW trace (freq: (N,), signal: complex (N,)) or a sweep ((M, N) each).

    Returns a dict of arrays: f0, f0_err, gamma, dbic, good (bool).
    Use f0[good] for the trustworthy points.
    """
    Z = np.atleast_2d(signal).astype(complex)
    F = np.broadcast_to(np.atleast_2d(freq).astype(float), Z.shape)
    rows = []
    for f, z in zip(F, Z):
        o = np.argsort(f)
        rows.append(_fit_one(f[o], z[o]))
    f0, f0_err, gamma, dbic, good = map(np.array, zip(*rows))
    warnings.warn(
        f"{good.sum()}/{len(good)} fits kept. These are CW frequencies: the readout tone is on "
        "during the drive, so f0 is AC-Stark shifted (typically several MHz below the bare "
        "qubit frequency) relative to saturation spectroscopy.", stacklevel=2)
    return dict(f0=f0, f0_err=f0_err, gamma=gamma, dbic=dbic, good=good.astype(bool))
