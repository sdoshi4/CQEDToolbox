"""Fit EJ/EC/EL jointly to the half-flux qubit line and the resonator curve.

Analysis-only: it reuses what the two sweeps already extracted, fits the
fluxonium spectrum to both at once, and writes the result back so the next
sweep aims its pump window with corrected parameters.

Both datasets are needed.  The qubit window alone does not identify EJ/EC/EL --
on the 2026-10-12 data a qubit-only fit returned EJ=13.2 against a design of
3.645, predicting f01(0)=8.28 GHz where the qubit actually sits at 4.7 GHz, and
fitting the half-flux curve no worse than the right answer did.  The resonator
curve breaks that degeneracy: the EJ=13.2 solution predicts a 0.03 MHz
resonator swing against a measured 1.78 MHz.

The gate is the fit's own uncertainty on f01(0).  No proxy on the input data
works: across 200 simulated devices, tolerance to resonator noise spans 168x
between the 10th and 90th percentile, and a swing/noise rule scores AUC 0.585
against 0.920 for sigma_f01.
"""

import logging
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.switch_backend("agg")

from labcore.analysis import DatasetAnalysis
from labcore.protocols.base import (ProtocolOperation, OperationStatus,
                                    CheckResult, CorrectionParameter,
                                    EvaluateResult)
from dataclasses import dataclass, field
from parameters import (
    ECParam, ELParam, EJParam, ZeroFluxCurrent, HalfFluxCurrent,
    CouplingG, ResonatorFr,
)
from flux_offset.pipeline import _lattice_in_range
from .fluxonium_spectrum import (
    fluxonium_f01, multi_start_fit, resonator_model, sigma_f01_from_result,
)

logger = logging.getLogger(__name__)

#: Measurement weights, GHz.  Only their ratio matters -- lmfit rescales the
#: covariance by the reduced chi-square -- and the measured ratio on real data
#: (2.1 MHz / 0.184 MHz) sits within 1.5x of these.
SIGMA_QUBIT = 5e-3
SIGMA_RES = 0.3e-3

#: Flux quanta cut from the resonator curve either side of half flux.  Both the
#: data and the model are ambiguous there: the avoided crossing splits the line
#: and `resonator_model` hops between the hybridised branches.
HALF_FLUX_EXCLUSION = 0.06
#: Resonator points kept after striding, and qubit points kept either side of
#: half flux.  Beyond this width the extractor picks the wrong peak often
#: enough to wreck the fit -- residuals of +100 to +230 MHz even at good SNR.
N_RES_TARGET = 19
QUBIT_HALF_WIDTH = 0.05

#: Start grid.  EL is the decisive coordinate, so the grid is denser in it.
EJ_SPAN, EC_SPAN, EL_SPAN = 0.50, 0.10, 0.10
N_EJ_STARTS, N_EL_STARTS = 3, 5
MAX_NFEV = 300

#: Warn-only data-quality limits, MHz.  Loose by design: sigma_f01 is the real
#: gate, and these only catch a regression.
MAX_RES_SCATTER = 0.3
MAX_QUBIT_SCATTER = 20.0


def _scatter(values):
    """Robust point-to-point scatter, as `res_spec.py` estimates noise."""
    values = np.asarray(values, float)
    if values.size < 2:
        return np.nan
    return 1.4826 * float(np.median(np.abs(np.diff(values)))) / np.sqrt(2)


@dataclass
class QubitFitF01Tolerance(CorrectionParameter):
    name: str = field(default="fluxonium_qubit_fit_f01_tol_mhz", init=False)
    description: str = field(default="Largest acceptable 1-sigma uncertainty on f01 at zero flux, MHz", init=False)

    def _qick_getter(self):
        return self.params.corrections.fluxonium_qubit_fit.f01_tol_mhz()

    def _qick_setter(self, value):
        self.params.corrections.fluxonium_qubit_fit.f01_tol_mhz(value)

    def _opx_getter(self):
        return self.params.corrections.fluxonium_qubit_fit.f01_tol_mhz()

    def _opx_setter(self, value):
        self.params.corrections.fluxonium_qubit_fit.f01_tol_mhz(value)


class FluxoniumQubitTheoryFit(ProtocolOperation):

    def __init__(self, params, sources=None, resonator_source=None, label="",
                 vary_g=False):
        super().__init__()

        # The saturation sweeps whose extracted qubit line this fits, and the
        # resonator sweep (or a replay of one) supplying the other dataset.
        self.sources = list(sources or [])
        self.resonator_source = resonator_source
        self.vary_g = vary_g
        # Both passes are the same class, so without a label their analysis
        # folders and report sections would collide.
        if label:
            self.name = f"{self.name}_{label}"

        self._register_inputs(
            zero_flux_current=ZeroFluxCurrent(params),
            half_flux_current=HalfFluxCurrent(params),
            coupling_g=CouplingG(params),
        )
        self._register_outputs(
            EC=ECParam(params),
            EL=ELParam(params),
            EJ=EJParam(params),
            resonator_fr=ResonatorFr(params),
        )
        self._register_correction_params(
            f01_tol_mhz=QubitFitF01Tolerance(params),
        )

        self._register_success_update(self.EJ, lambda: float(self.EJ_fit))
        self._register_success_update(self.EC, lambda: float(self.EC_fit))
        self._register_success_update(self.EL, lambda: float(self.EL_fit))
        self._register_success_update(self.resonator_fr, lambda: float(self.fr_fit))

        self.condition = ("Success if the joint fit pins f01 at zero flux to "
                          "within the required uncertainty")
        self.max_attempts = 1

        self.fit_result = None
        self.flux_qubit = self.freq_qubit = None
        self.flux_res = self.freq_res = self.freq_res_dense = None
        self.EJ_fit = self.EC_fit = self.EL_fit = self.fr_fit = None
        self.sigma_f01 = self.f01_zero = self.chi2_spread = None
        self.fit_error = None

    # --- no measurement of its own -------------------------------------------

    def _measure_qick(self) -> Path:
        return self._reuse_source_data()

    def _measure_dummy(self) -> Path:
        return self._reuse_source_data()

    def _reuse_source_data(self) -> Path:
        if not self.sources or self.sources[-1].data_loc is None:
            raise RuntimeError(
                "FluxoniumQubitTheoryFit needs the SaturationSpectroscopyVsFlux "
                "operations it follows; pass sources=[<those operations>]."
            )
        if self.resonator_source is None:
            raise RuntimeError(
                "FluxoniumQubitTheoryFit needs the resonator curve to break the "
                "half-flux degeneracy; pass resonator_source=<the "
                "ResonatorSpectroscopyVsFlux operation, or a replay of one>."
            )
        return self.sources[-1].data_loc

    def _load_data_qick(self):
        pass

    def _load_data_dummy(self):
        pass

    # --- building the two datasets -------------------------------------------

    def _flux(self, currents):
        """Bias current -> external flux in units of the flux quantum."""
        zero, half = float(self.zero_flux_current()), float(self.half_flux_current())
        return 0.5 * (np.asarray(currents, float) - zero) / (half - zero)

    def _qubit_points(self):
        """Fitted (flux, f01) near half flux, from every saturation sweep.

        Both cuts are needed.  `found` already applies the SNR threshold, which
        removes low-contrast points; the flux window removes the far wings,
        where the extractor picks the wrong peak often enough to leave +100 to
        +230 MHz residuals *at good SNR*.  Together they take the residual on
        real data from 43-73 MHz to 2.1 MHz.
        """
        flux, freq = [], []
        self._qubit_all = ([], [])    # every found point, for the report figure
        for source in self.sources:
            found = np.asarray(getattr(source, "found", []), bool)
            if not found.any():
                continue
            phi = self._flux(np.asarray(source.currents, float)[found])
            keep = np.abs(phi - 0.5) <= QUBIT_HALF_WIDTH
            flux.append(phi[keep])
            freq.append(np.asarray(source.peak_freq, float)[found][keep] * 1e-3)
            self._qubit_all[0].extend(phi)
            self._qubit_all[1].extend(np.asarray(source.peak_freq, float)[found] * 1e-3)
        if not flux:
            return None, None
        flux, freq = np.concatenate(flux), np.concatenate(freq)
        order = np.argsort(flux)
        return flux[order], freq[order]

    def _resonator_points(self):
        """One period of the resonator curve, half-flux regions removed.

        One notch per trace by construction: the two-notch traces all sit
        inside the half-flux exclusion, so after the cut there is nothing to
        choose between.  A trace that still carries two is ambiguous and is
        dropped rather than guessed at.

        Deliberately not `_resonator_probe`'s deepest-within-band rule from
        sat_spec_vs_flux: that one is right for placing the readout tone, but
        here it rejects the steep points either side of the exclusion, which
        are the most informative in the whole curve.
        """
        source = self.resonator_source
        currents = np.asarray(source.independents["flux"], float)
        centres = np.atleast_2d(np.asarray(source.notch_centres, float))

        single = np.sum(np.isfinite(centres), axis=1) == 1
        freq = np.nanmax(np.where(np.isfinite(centres), centres, -np.inf), axis=1)

        zero, half = float(self.zero_flux_current()), float(self.half_flux_current())
        period = 2 * (half - zero)
        # One period = the span between consecutive half-flux points, which
        # puts the ambiguous regions at both ends.
        lattice = _lattice_in_range(half, period, currents.min(), currents.max())
        if len(lattice) < 2:
            raise RuntimeError(
                f"the resonator sweep spans {currents.min():.0f}-"
                f"{currents.max():.0f} uA, under one {period:.0f} uA period; "
                f"the joint fit needs a full period"
            )

        best = None
        for lo, hi in zip(lattice, lattice[1:]):
            keep = single & (currents >= lo) & (currents <= hi)
            keep &= np.abs(self._flux(currents) % 1.0 - 0.5) >= HALF_FLUX_EXCLUSION
            if best is None or keep.sum() > best.sum():
                best = keep

        # The dense curve, kept for the scatter estimate: point-to-point only
        # measures noise while neighbours are close in flux.  On the strided
        # series it picks up the curve's own slope instead -- 0.29 MHz against
        # 0.04 MHz on the same data.
        self.freq_res_dense = freq[best] * 1e-3

        stride = max(1, int(best.sum()) // N_RES_TARGET)
        fitted = np.isfinite(centres)   # every notch, for the report figure
        self._res_all = (self._flux(np.broadcast_to(currents[:, None], centres.shape)[fitted]),
                         centres[fitted] * 1e-3)
        return self._flux(currents[best][::stride]), freq[best][::stride] * 1e-3

    def _warn_on_data_quality(self):
        """Log the scatter on both datasets; warn when either looks unusual.

        Warn, never fail.  sigma_f01 is the gate; no criterion on the input
        data predicts it well enough to reject on.
        """
        res = 1e3 * _scatter(self.freq_res_dense)
        # Against a smooth curve, so the qubit line's own curvature is not
        # counted as noise.
        trend = np.polyval(np.polyfit(self.flux_qubit, self.freq_qubit, 4),
                           self.flux_qubit)
        qubit = 1e3 * _scatter(self.freq_qubit - trend)
        logger.info(f"data quality: resonator scatter {res:.3f} MHz "
                    f"(warn above {MAX_RES_SCATTER}), qubit scatter "
                    f"{qubit:.1f} MHz (warn above {MAX_QUBIT_SCATTER})")
        if res > MAX_RES_SCATTER:
            logger.warning(f"resonator scatter {res:.3f} MHz is above "
                           f"{MAX_RES_SCATTER} MHz; the fit may not pin f01(0)")
        if qubit > MAX_QUBIT_SCATTER:
            logger.warning(f"qubit scatter {qubit:.1f} MHz is above "
                           f"{MAX_QUBIT_SCATTER} MHz")

    # --- analysis -------------------------------------------------------------

    def analyze(self):
        self.fit_result = None
        self.EJ_fit = self.EC_fit = self.EL_fit = self.fr_fit = None
        self.sigma_f01 = self.f01_zero = self.chi2_spread = None
        self.fit_error = None

        self.flux_qubit, self.freq_qubit = self._qubit_points()
        if self.flux_qubit is None or len(self.flux_qubit) < 6:
            self.fit_error = "fewer than 6 qubit points survived the SNR and flux cuts"
            logger.warning(self.fit_error)
            return
        self.flux_res, self.freq_res = self._resonator_points()
        self._warn_on_data_quality()

        EJ0, EC0, EL0 = float(self.EJ()), float(self.EC()), float(self.EL())
        logger.info(f"joint fit: {len(self.flux_qubit)} qubit + "
                    f"{len(self.flux_res)} resonator points, "
                    f"{N_EJ_STARTS * N_EL_STARTS} starts")
        try:
            self.fit_result, self.chi2_spread = multi_start_fit(
                self.flux_qubit, self.freq_qubit, self.flux_res, self.freq_res,
                EJ_starts=EJ0 * (1 + np.linspace(-EJ_SPAN, EJ_SPAN, N_EJ_STARTS)),
                EC_starts=[EC0],
                EL_starts=EL0 * (1 + np.linspace(-EL_SPAN, EL_SPAN, N_EL_STARTS)),
                g=float(self.coupling_g()), fr0=float(self.resonator_fr()),
                sigma_qubit=SIGMA_QUBIT, sigma_res=SIGMA_RES,
                max_nfev=MAX_NFEV, vary_g=self.vary_g,
            )
        except Exception as exc:
            self.fit_error = f"joint fit failed: {exc}"
            logger.warning(self.fit_error)
            return

        p = self.fit_result.params
        self.EJ_fit, self.EC_fit = float(p["EJ"].value), float(p["EC"].value)
        self.EL_fit, self.fr_fit = float(p["EL"].value), float(p["fr"].value)
        self.sigma_f01 = sigma_f01_from_result(self.fit_result)
        self.f01_zero = fluxonium_f01(self.EJ_fit, self.EC_fit, self.EL_fit, 0.0)
        logger.info(f"EJ={self.EJ_fit:.4f}, EC={self.EC_fit:.4f}, "
                    f"EL={self.EL_fit:.4f}, fr={self.fr_fit:.5f} GHz; "
                    f"f01(0)={self.f01_zero:.4f} GHz "
                    f"+- {self.sigma_f01:.1f} MHz")

        self._save_analysis()

    def _save_analysis(self):
        model_q = np.array([fluxonium_f01(self.EJ_fit, self.EC_fit, self.EL_fit, f)
                            for f in self.flux_qubit])
        model_r = resonator_model(self.flux_res, self.EJ_fit, self.EC_fit,
                                  self.EL_fit, float(self.coupling_g()), self.fr_fit)

        with DatasetAnalysis(self.data_loc.parent, self.name) as ds:
            ds.add(
                flux_qubit=self.flux_qubit, f01_measured_ghz=self.freq_qubit,
                f01_model_ghz=model_q,
                flux_res=self.flux_res, fr_measured_ghz=self.freq_res,
                fr_model_ghz=model_r,
                EJ_ghz=self.EJ_fit, EC_ghz=self.EC_fit, EL_ghz=self.EL_fit,
                fr_ghz=self.fr_fit, f01_zero_ghz=self.f01_zero,
                sigma_f01_mhz=self.sigma_f01, chi2=float(self.fit_result.chisqr),
            )
            fig, axes = plt.subplots(3, 2, figsize=(11, 9),
                                     gridspec_kw={"height_ratios": [3, 3, 1]})
            for col, (flux, meas, model, label, (all_flux, all_freq)) in enumerate((
                (self.flux_qubit, self.freq_qubit, model_q, "Qubit f01 (GHz)", self._qubit_all),
                (self.flux_res, self.freq_res, model_r, "Resonator (GHz)", self._res_all),
            )):
                # Top: every extracted point, with the ones the fit used marked.
                axes[0, col].plot(all_flux, all_freq, ".", color="0.7", label="extracted")
                axes[0, col].plot(flux, meas, "o", ms=5, mfc="none", label="used in fit")
                axes[0, col].set_ylabel(label)
                axes[0, col].set_title(f"{len(flux)} of {len(all_flux)} points used")
                axes[0, col].legend(fontsize="small")
                axes[1, col].sharex(axes[2, col])
                axes[1, col].plot(flux, meas, "o", ms=4, label="measured")
                axes[1, col].plot(flux, model, "-", label="joint fit")
                axes[1, col].set_ylabel(label)
                axes[1, col].legend(fontsize="small")
                axes[2, col].plot(flux, (model - meas) * 1e3, ".-")
                axes[2, col].axhline(0, color="k", lw=0.5)
                axes[2, col].set_xlabel("External flux ($\\Phi_0$)")
                axes[2, col].set_ylabel("Residual (MHz)")
            axes[1, 0].set_title(f"EJ={self.EJ_fit:.4f}  EC={self.EC_fit:.4f}  "
                                 f"EL={self.EL_fit:.4f} GHz")
            axes[1, 1].set_title(f"f01(0) = {self.f01_zero:.4f} GHz "
                                 f"+- {self.sigma_f01:.1f} MHz")
            fig.tight_layout()
            image_path = ds._new_file_path(ds.savefolders[1], self.name, suffix="png")
            # _new_file_path only builds the name; the folder is not created
            # until DatasetAnalysis.save() runs on __exit__, after this write.
            image_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(image_path)
            plt.close(fig)
            self.figure_paths.append(image_path)

    # --- checks ---------------------------------------------------------------

    def evaluate(self) -> EvaluateResult:
        if self.fit_result is None:
            reason = self.fit_error or "analyze() did not run"
            self.report_output.append(
                f"## Fluxonium Qubit Theory Fit\n**Failed:** {reason}\n"
            )
            logger.warning(f"fit_converged: {reason}")
            return EvaluateResult(
                OperationStatus.FAILURE,
                [CheckResult("fit_converged", False, reason)],
            )

        tol = float(self.f01_tol_mhz())
        checks = [
            CheckResult(
                "fit_converged", self.fit_result.covar is not None,
                "lmfit produced a covariance matrix" if self.fit_result.covar is not None
                else "lmfit produced no covariance, so f01(0) has no uncertainty",
            ),
            # The only gate.  A narrow or noisy dataset shows up here directly,
            # which is why there is no separate coverage or residual check.
            CheckResult(
                "f01_uncertainty", self.sigma_f01 <= tol,
                f"f01(0) = {self.f01_zero:.4f} GHz +- {self.sigma_f01:.1f} MHz "
                f"(limit {tol:.0f} MHz)",
            ),
        ]

        self.report_output.append(self._report_block())
        for check in checks:
            if not check.passed:
                logger.warning(f"{check.name}: {check.description}")
        return EvaluateResult(
            OperationStatus.SUCCESS if all(c.passed for c in checks)
            else OperationStatus.FAILURE,
            checks,
        )

    def _report_block(self) -> str:
        return "\n".join([
            "## Fluxonium Qubit Theory Fit",
            f"Joint fit over {len(self.flux_qubit)} qubit and "
            f"{len(self.flux_res)} resonator points",
            f"EJ = {self.EJ_fit:.5f} GHz",
            f"EC = {self.EC_fit:.5f} GHz",
            f"EL = {self.EL_fit:.5f} GHz",
            f"fr = {self.fr_fit:.5f} GHz",
            f"**f01(0) = {self.f01_zero:.4f} GHz +- {self.sigma_f01:.1f} MHz**",
            f"chi2 = {self.fit_result.chisqr:.2f}, worst/best start "
            f"{self.chi2_spread:.0f}x",
        ]) + "\n"

    def correct(self, result: EvaluateResult) -> EvaluateResult:
        """Attach the fit figure before the base class adds the check table."""
        figures = list(self.figure_paths)
        self.figure_paths.clear()
        for path in figures:
            self.report_output.extend(["\n**Joint spectrum fit:**\n", path.resolve()])
        return super().correct(result)
