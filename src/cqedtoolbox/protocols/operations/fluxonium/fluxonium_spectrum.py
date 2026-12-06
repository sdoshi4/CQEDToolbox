"""Fluxonium and fluxonium+resonator spectra, and the joint fit over both.

The qubit line near half flux does not identify EJ/EC/EL on its own: parameter
sets differing fourfold in EJ fit it equally well while disagreeing by GHz at
zero flux.  The resonator-vs-flux curve carries what that window lacks, so
everything here exists to fit the two together and to say how far the result
can be trusted -- `sigma_f01_from_result` is the number the protocol gates on.

Ported from `qick/ResonatorHalfFluxFitting/helpers.py`, which is where the
approach was developed and validated.

``scqubits`` is imported at call time rather than at module import, so this
module can be imported on machines that only run measurements.  Install it with
the ``theory`` extra.
"""

import itertools
import logging

import lmfit
import numpy as np
from lmfit import Minimizer, Parameters

logger = logging.getLogger(__name__)

#: Fluxonium charge-basis cutoff.
CUTOFF = 120
#: Levels kept per subsystem, and dressed levels solved for, in the joint space.
FLUXONIUM_TRUNCATED_DIM = 10
OSCILLATOR_TRUNCATED_DIM = 6
EVALS_COUNT = 16


def _scq():
    """Import scqubits on demand, with an actionable error if it is absent."""
    try:
        import scqubits
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "scqubits is required for the fluxonium theory fit. "
            "Install it with: pip install 'cqedtoolbox[theory]'"
        ) from exc
    _patch_scqubits_sparse(scqubits)
    return scqubits


def _patch_scqubits_sparse(scqubits):
    """Make scqubits accept qutip >= 5.3, which hands back scipy sparse *arrays*.

    scqubits 4.3.1 converts every qutip operator with
    `Qobj_to_scipy_csc_matrix` and then type-checks the result against
    `csc_matrix`.  From qutip 5.3 that conversion yields a `csc_array`, which
    is not a `csc_matrix` subclass, so building any HilbertSpace Hamiltonian
    fails with "Unsupported operator type: csc_array".  Wrapping the converter
    to return a `csc_matrix` restores the type scqubits expects; it is a no-op
    on older qutip.  Patched once, in every module that imported the name.
    """
    import scipy.sparse as sparse
    from scqubits.utils import misc, spectrum_utils
    import scqubits.utils as utils

    original = misc.Qobj_to_scipy_csc_matrix
    if getattr(original, "_csc_matrix_patch", False):
        return

    def to_csc_matrix(qobj):
        return sparse.csc_matrix(original(qobj))

    to_csc_matrix._csc_matrix_patch = True
    for module in (misc, spectrum_utils, utils):
        if hasattr(module, "Qobj_to_scipy_csc_matrix"):
            module.Qobj_to_scipy_csc_matrix = to_csc_matrix


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def fluxonium_f01(EJ, EC, EL, flux, cutoff=CUTOFF):
    """Bare |0> -> |1> transition frequency (GHz) at fractional external flux.

    Bare rather than the dressed transition `resonator_model` builds: measured
    against it (EJ/EC/EL = 5.3/1.0/0.5, g = 0.067, fr = 6.46) the dressing
    moves f01 by -2.19 MHz at zero flux and under 0.05 MHz at half.  Not worth
    taking where g and fr are themselves predictions -- it would rest on five
    estimates instead of three to buy a shift smaller than EJ/EC/EL's own
    uncertainty, and it fails asymmetrically: g^2/(f01 - fr) diverges if a
    stale fr sits near f01, so a bad input gives a *large* wrong answer.  Use
    `dispersive_shift` to check that regime rather than to correct it.
    """
    qubit = _scq().Fluxonium(EJ=EJ, EC=EC, EL=EL, cutoff=cutoff, flux=float(flux))
    evals = qubit.eigenvals(evals_count=2)
    return float(evals[1] - evals[0])


def dispersive_shift(f01, g, fr):
    """Diagnostic g^2/(f01 - fr), in the units of `f01`; NaN on resonance."""
    detuning = float(f01) - float(fr)
    return np.nan if detuning == 0 else float(g) ** 2 / detuning


def resonator_model(fluxes, EJ, EC, EL, g, fr):
    """Dressed resonator-like transition (GHz) at each fractional flux.

    The dressed level is found by maximum overlap with the bare product state
    rather than by `hilbertspace.energy_by_bare_index()`, which returns NaN
    whenever no dressed state clears `scq.settings.OVERLAP_THRESHOLD`.  That
    happens wherever a fluxonium level is near-degenerate with the resonator --
    the accidental 0->2 resonance, for one -- and a single NaN aborts the whole
    fit.  argmax applies no threshold, so it always returns a level.

    At such a crossing the "resonator-like" label is genuinely ambiguous and
    this hops between the two hybridised branches, which is why the half-flux
    windows are cut from the data before fitting.
    """
    scq = _scq()
    frequencies = []

    for flux in fluxes:
        fluxonium = scq.Fluxonium(EJ=EJ, EC=EC, EL=EL, cutoff=CUTOFF,
                                  flux=float(flux),
                                  truncated_dim=FLUXONIUM_TRUNCATED_DIM)
        resonator = scq.Oscillator(E_osc=fr,
                                   truncated_dim=OSCILLATOR_TRUNCATED_DIM)

        hilbertspace = scq.HilbertSpace([fluxonium, resonator])
        hilbertspace.add_interaction(
            g=g * -1j,
            op1=(fluxonium.n_operator, fluxonium),
            op2=(resonator.annihilation_operator()
                 - resonator.creation_operator(), resonator),
            add_hc=False,
        )
        evals, evecs = hilbertspace.eigensys(evals_count=EVALS_COUNT)

        def closest(bare):
            overlap = [abs(complex(vec.dag() * bare)) ** 2 for vec in evecs]
            return evals[int(np.argmax(overlap))]

        frequencies.append(closest(hilbertspace.bare_productstate((0, 1)))
                           - closest(hilbertspace.bare_productstate((0, 0))))

    return np.asarray(frequencies, dtype=float)


# ---------------------------------------------------------------------------
# Joint fit
# ---------------------------------------------------------------------------

def joint_residual(params, flux_qubit, freq_qubit, flux_res, freq_res,
                   sigma_qubit, sigma_res):
    """One residual vector over both datasets, each weighted by its sigma.

    Only the *ratio* of the two sigmas matters: lmfit rescales the covariance
    by the reduced chi-square (`scale_covar=True`), so a common factor on both
    leaves the reported uncertainties unchanged.
    """
    EJ = params["EJ"].value
    EC = params["EC"].value
    EL = params["EL"].value

    pred_qubit = np.array([fluxonium_f01(EJ, EC, EL, flux)
                           for flux in np.asarray(flux_qubit)])
    pred_res = resonator_model(np.asarray(flux_res), EJ, EC, EL,
                               g=params["g"].value, fr=params["fr"].value)

    return np.concatenate([
        (np.asarray(freq_qubit) - pred_qubit) / sigma_qubit,
        (np.asarray(freq_res) - pred_res) / sigma_res,
    ])


def build_params(EJ0, EC0, EL0, g0, fr0, fr_window=0.010,
                 vary_g=False, g_fraction=0.03):
    """Start values and bounds for one fit.  `fr` moves within `fr_window` GHz.

    `g` is fixed by default: freeing it cost 3-5x the runtime for under 1% of
    chi-square on real data, inflated sigma_f01, and in 3 of 5 configurations
    left lmfit unable to produce a covariance at all.
    """
    params = Parameters()
    params.add("EJ", value=EJ0, min=1.0, max=8.0)
    params.add("EC", value=EC0, min=0.3, max=3.0)
    params.add("EL", value=EL0, min=0.1, max=1.5)
    params.add("fr", value=fr0, min=fr0 - fr_window, max=fr0 + fr_window)
    params.add("g", value=g0, vary=vary_g,
               min=g0 * (1 - g_fraction), max=g0 * (1 + g_fraction))
    return params


def multi_start_fit(flux_qubit, freq_qubit, flux_res, freq_res,
                    EJ_starts, EC_starts, EL_starts, g, fr0,
                    sigma_qubit, sigma_res, max_nfev=300, **param_kwargs):
    """Fit from every start in the grid and keep the lowest chi-square.

    This is the part that makes the fit work.  leastsq is a local optimiser and
    the chi-square surface is badly non-convex -- the resonator trace carries
    only a few MHz of signal and EJ and EL are ~97% anti-correlated, so there
    is a long curved valley holding more than one basin.  On real data the
    worst start lands 1600x higher in chi-square than the best, and a start
    from the design values alone reaches chi2 ~ 2011 where the grid reaches 7.6.

    EL is the decisive coordinate, not EJ: it is the dominant shape knob for
    the resonator trace (0.83 MHz rms per 1%, against 0.20 for EJ and 0.12 for
    EC), so the grid should stay denser in EL.
    """
    results = []
    for EJ0, EC0, EL0 in itertools.product(EJ_starts, EC_starts, EL_starts):
        minimizer = Minimizer(
            joint_residual,
            build_params(EJ0, EC0, EL0, g, fr0, **param_kwargs),
            fcn_args=(flux_qubit, freq_qubit, flux_res, freq_res,
                      sigma_qubit, sigma_res),
        )
        try:
            results.append(minimizer.minimize(max_nfev=max_nfev))
        except Exception as exc:
            logger.warning(f"start EJ={EJ0:.3f} EC={EC0:.3f} EL={EL0:.3f} "
                           f"failed: {exc}")

    if not results:
        raise RuntimeError("every start point failed")

    best = min(results, key=lambda r: r.chisqr)
    spread = max(r.chisqr for r in results) / best.chisqr
    logger.info(f"best of {len(results)} starts: chi2={best.chisqr:.2f}, "
                f"worst/best {spread:.0f}x (a large ratio is the local-minimum "
                f"problem, not noise)")
    return best, spread


# ---------------------------------------------------------------------------
# How far the result can be trusted
# ---------------------------------------------------------------------------

def f01_zero_grad(EJ, EC, EL):
    """d f01(0) / d(EJ, EC, EL), by central difference."""
    values = np.array([EJ, EC, EL], dtype=float)
    gradient = np.zeros(3)
    for k in range(3):
        step = np.zeros(3)
        step[k] = 1e-5 * values[k]
        gradient[k] = (fluxonium_f01(*(values + step), 0.0)
                       - fluxonium_f01(*(values - step), 0.0)) / (2 * step[k])
    return gradient


def sigma_f01_from_result(result):
    """1-sigma uncertainty on f01(0), in MHz, from the fit's covariance.

    Infinite when lmfit produced no covariance, which is itself a failure.
    """
    if result.covar is None:
        return np.inf
    names = result.var_names
    gradient = np.zeros(len(names))
    gradient[[names.index(k) for k in ("EJ", "EC", "EL")]] = f01_zero_grad(
        *[result.params[k].value for k in ("EJ", "EC", "EL")]
    )
    return 1e3 * float(np.sqrt(abs(gradient @ result.covar @ gradient)))
