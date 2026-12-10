"""Physical afterglow models with afterglowpy (Ryan et al. 2020, ApJ 896, 166; MIT licence): synchrotron emission from
the forward shock of a decelerating relativistic jet, top-hat or Gaussian, seen on- or off-axis.
Optional dependency: pip install 'starithm-toolkit[afterglow]'.

Parameters (θ in radians): log10_E0 (isotropic-equivalent core energy, erg), theta_c (core half-opening angle),
log10_n0 (ISM density, cm^-3), p (electron index), log10_eps_e, log10_eps_B (energy fractions), theta_obs (viewing
angle). xi_N = 1; a Gaussian jet's wings extend to 4 θ_c; d_L from z (Planck18).

The fit uses detections with a known band frequency: AB (or Vega, converted) magnitudes at the band's pivot
wavelength and flux densities in mJy / µJy / Jy, radio bands written like "6 GHz" and X-ray like "1 keV" (turn an
integrated "0.3-10 keV" flux into one with fluxdensity.xray_to_flux_density first). Optical, X-ray and radio fitted
together are what separate E0, n0, ε_e and ε_B; bin_dex merges dense bands (a Swift-XRT light curve) in log time so they
do not outweigh a handful of optical or radio points. It minimises
χ² = Σ [(log10 F_model − log10 F_obs) / σ_log]², σ_log = 0.4 √(σ_m² + floor²), with bounded least squares from
several starts (seconds); posterior=True adds emcee with flat priors inside the bounds (top-hat ≈ 1–2 min).

Host-galaxy dust (host_extinction=True): a free A_B in the host's rest frame with the SMC law of Pei (1992),
A_λ = A_B · ξ(λ/(1+z)), applied to UV / optical / IR points only (X-ray absorption and the Lyman-α forest are not
modelled: leave bands blueward of Lyman-α out at high z).

Not modelled: reverse shock, energy injection, synchrotron self-absorption (SimpleSpec: radio
below ν_a will be wrong), inverse Compton. Optical-only data constrain combinations of E0, n0, ε_e and ε_B, not each
one: expect wide, correlated intervals.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .convert import band_frequency, flux_to_mjy, mjy_to_mag, vega_to_ab
from .restframe import distance

PARAMS = ["log10_E0", "theta_c", "log10_n0", "p", "log10_eps_e", "log10_eps_B", "theta_obs"]
BOUNDS = {"log10_E0": (48.0, 56.0), "theta_c": (0.01, 0.5), "log10_n0": (-6.0, 2.0), "p": (2.01, 3.0),
          "log10_eps_e": (-5.0, 0.0), "log10_eps_B": (-6.0, 0.0), "theta_obs": (0.0, 0.8)}
START = {"log10_E0": 52.0, "theta_c": 0.1, "log10_n0": -1.0, "p": 2.2, "log10_eps_e": -1.0, "log10_eps_B": -3.0, "theta_obs": 0.0}
DEFAULT_FIXED = {"theta_obs": 0.0, "log10_eps_e": -1.0}
HOST_BOUNDS, HOST_START = (0.0, 3.0), 0.2

# Pei (1992, ApJ 395, 130) SMC extinction: ξ(λ) = A_λ / A_B = Σ a_i / [(λ/λ_i)^n_i + (λ_i/λ)^n_i + b_i], λ in µm.
_PEI_SMC = [(185, 0.042, 90, 2), (27, 0.08, 5.50, 4), (0.005, 0.22, -1.95, 2), (0.010, 9.7, -1.95, 2),
            (0.012, 18, -1.80, 2), (0.030, 25, 0.0, 2)]


def smc_xi(lam_um):
    lam = np.asarray(lam_um, dtype=float)
    return sum(a / ((lam / l) ** n + (l / lam) ** n + b) for a, l, b, n in _PEI_SMC)


def host_factor(nu_hz, z: float, a_b: float) -> np.ndarray:
    """Transmission 10^(−0.4 A_λ) of host dust (SMC, A_B in the host frame) at observed frequencies; 1 outside the
    rest-frame UV-to-IR range (0.09–10 µm), so X-ray and radio are untouched."""
    nu = np.asarray(nu_hz, dtype=float)
    lam_rest = 2.99792458e14 / nu / (1 + z)  # µm
    inside = (lam_rest > 0.0912) & (lam_rest < 10)
    xi = np.where(inside, smc_xi(np.clip(lam_rest, 0.0912, 10)), 0.0)
    return 10 ** (-0.4 * a_b * xi)


def _grb():
    try:
        import afterglowpy
    except ImportError as e:  # pragma: no cover - depends on the extra
        raise ImportError("afterglow models need afterglowpy: pip install 'starithm-toolkit[afterglow]'") from e
    return afterglowpy


def model_flux_mjy(params: dict, z: float, t_s, nu_hz, jet: str = "tophat") -> np.ndarray:
    """Model flux density in mJy at observer times t_s (s after T0) and frequencies nu_hz (Hz)."""
    grb = _grb()
    p = {**START, **params}
    jt = {"tophat": grb.jet.TopHat, "gaussian": grb.jet.Gaussian}[jet]
    tc = float(p["theta_c"])
    Z = dict(jetType=jt, specType=grb.jet.SimpleSpec, thetaObs=float(p["theta_obs"]), E0=10 ** float(p["log10_E0"]),
             thetaCore=tc, thetaWing=4 * tc if jet == "gaussian" else tc, n0=10 ** float(p["log10_n0"]), p=float(p["p"]),
             epsilon_e=10 ** float(p["log10_eps_e"]), epsilon_B=10 ** float(p["log10_eps_B"]), xi_N=1.0,
             d_L=distance(z)["d_L_cm"], z=z)
    t = np.atleast_1d(np.asarray(t_s, dtype=float))
    nu = np.broadcast_to(np.asarray(nu_hz, dtype=float), t.shape)
    return np.asarray(grb.fluxDensity(t, nu, **Z), dtype=float)


def _points(table, floor: float):
    pts, lims, skipped = [], [], set()
    for r in table:
        t = r["t"]
        if t is None or t != t or not t > 0:
            continue
        nu = band_frequency(r["band"])
        if not nu:
            skipped.add(r["band"])
            continue
        m = r["mag"]
        if m is not None and m == m:
            if r["system"] == "Vega":
                try:
                    m = vega_to_ab(m, r["band"])
                except ValueError:
                    skipped.add(r["band"]); continue
            f = 10 ** (-0.4 * (m - 16.4))  # mJy (AB: 1 mJy = 16.40 mag)
            e = r["mag_err"] if (r["mag_err"] is not None and r["mag_err"] == r["mag_err"] and r["mag_err"] > 0) else 0.1
        else:
            f = flux_to_mjy(r["flux"], r["flux_unit"])
            if f is None or not f > 0:
                skipped.add(r["band"]); continue
            fe = flux_to_mjy(r["flux_err"], r["flux_unit"])
            e = 2.5 / math.log(10) * fe / f if fe and fe > 0 else 0.1
        item = (float(t), nu, f, 0.4 * math.hypot(e, floor), r["band"], r["source"])
        (lims if r["limit"] else pts).append(item)
    return pts, lims, skipped


def fit_afterglow(table, z: float, jet: str = "tophat", fixed: dict | None = None, posterior: bool = False,
                  nwalkers: int = 32, nsteps: int = 1000, starts: int = 6, floor: float = 0.05, seed: int = 1,
                  bin_dex: float | None = None, bin_min_points: int = 10, t_min_s: float | None = None,
                  t_max_s: float | None = None, host_extinction: bool = False) -> dict:
    """Fit an afterglowpy model. fixed: parameters held fixed (default theta_obs = 0 and log10_eps_e = −1; pass
    fixed={} to free everything). Returns the best fit, χ², points used with their sources, limits the model breaks,
    and with posterior=True emcee medians with 16th / 84th percentiles. bin_dex (e.g. 0.1): bands with at least
    bin_min_points detections are merged into bins that wide in log10 t before fitting, and each bin keeps the error
    floor (binning N points would otherwise shrink its error by √N). t_min_s / t_max_s: fit only this window (leave out
    early flares and the steep decay, which are not forward-shock emission). host_extinction=True adds a free host A_B
    (SMC, Pei 1992), reported as host_A_B."""
    from scipy.optimize import least_squares

    fixed = dict(DEFAULT_FIXED if fixed is None else fixed)
    for k in fixed:
        if k not in PARAMS:
            raise ValueError(f"unknown parameter {k!r} (known: {', '.join(PARAMS)})")
    free = [k for k in PARAMS if k not in fixed]
    pts, lims, skipped = _points(table, floor)
    if t_min_s is not None or t_max_s is not None:
        inside = lambda p_: (t_min_s is None or p_[0] >= t_min_s) and (t_max_s is None or p_[0] <= t_max_s)  # noqa: E731
        pts, lims = [p_ for p_ in pts if inside(p_)], [p_ for p_ in lims if inside(p_)]
    binned = {}
    if bin_dex:
        from .fluxdensity import bin_log_time
        by_band: dict = {}
        for p_ in pts:
            by_band.setdefault(p_[4], []).append(p_)
        pts = []
        for b, ps in by_band.items():
            if len(ps) >= bin_min_points:
                merged = [(q[0], q[1], q[2], math.hypot(q[3], 0.4 * floor), q[4], q[5]) for q in bin_log_time(ps, bin_dex)]
                binned[b] = {"points": len(ps), "bins": len(merged)}
                pts += merged
            else:
                pts += ps
    if len(pts) < len(free) + 1:
        return {"fit": None, "reason": f"{len(pts)} usable detections for {len(free)} free parameters", "skipped_bands": sorted(skipped)}
    t = np.array([p[0] for p in pts]); nu = np.array([p[1] for p in pts])
    y = np.log10([p[2] for p in pts]); s = np.array([p[3] for p in pts])
    names = free + (["host_A_B"] if host_extinction else [])
    lo = np.array([BOUNDS[k][0] for k in free] + ([HOST_BOUNDS[0]] if host_extinction else []))
    hi = np.array([BOUNDS[k][1] for k in free] + ([HOST_BOUNDS[1]] if host_extinction else []))

    def full(x):
        return {**fixed, **dict(zip(free, x[:len(free)]))}

    def a_b(x):
        return float(x[len(free)]) if host_extinction else 0.0

    def resid(x):
        f = model_flux_mjy(full(x), z, t, nu, jet) * host_factor(nu, z, a_b(x))
        with np.errstate(divide="ignore"):
            r = (np.log10(np.clip(f, 1e-300, None)) - y) / s
        return np.where(np.isfinite(r), r, 1e3)

    t0 = time.time()
    rng = np.random.default_rng(seed)
    x_start = np.clip([START[k] for k in free] + ([HOST_START] if host_extinction else []), lo + 1e-6, hi - 1e-6)
    tries = [x_start] + [lo + (hi - lo) * rng.uniform(0.15, 0.85, len(names)) for _ in range(max(0, starts - 1))]
    best = None
    for x0 in tries:
        try:
            r = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", max_nfev=400)
        except Exception:  # noqa: BLE001 - a start the model cannot evaluate
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return {"fit": None, "reason": "the model could not be evaluated from any start"}
    best_from = "bounded least squares"
    posterior_out = None
    lsq_outside = []
    if posterior:
        import emcee

        def logp(x):
            if np.any(x <= lo) or np.any(x >= hi):
                return -np.inf
            return -0.5 * float(np.sum(resid(x) ** 2))
        ndim = len(names); nw = max(nwalkers, 2 * ndim + 2)
        p0 = np.clip(best.x + 1e-3 * (hi - lo) * rng.standard_normal((nw, ndim)), lo + 1e-6, hi - 1e-6)
        sampler = emcee.EnsembleSampler(nw, ndim, logp)
        sampler.run_mcmc(p0, nsteps, progress=False)
        chain = sampler.get_chain(discard=nsteps // 3, thin=5, flat=True)
        pct = {k: np.percentile(chain[:, i], [16, 50, 84]) for i, k in enumerate(names)}
        posterior_out = {k: dict(zip(("p16", "median", "p84"), (round(float(v), 4) for v in pct[k]))) for k in names}
        lsq_outside = [k for i, k in enumerate(names) if not pct[k][0] <= best.x[i] <= pct[k][2]]
        # The sampler can find a better point than the least-squares starts did (a local minimum): use it.
        lp = sampler.get_log_prob(flat=True); allx = sampler.get_chain(flat=True)
        i_best = int(np.argmax(lp))
        if -2 * lp[i_best] < 2 * best.cost - 1e-6:
            try:
                r = least_squares(resid, np.clip(allx[i_best], lo + 1e-9, hi - 1e-9), bounds=(lo, hi), x_scale="jac", max_nfev=400)
                best = r if r.cost < -lp[i_best] else type("B", (), {"x": allx[i_best], "cost": -lp[i_best]})()
            except Exception:  # noqa: BLE001
                best = type("B", (), {"x": allx[i_best], "cost": -lp[i_best]})()
            best_from = "the posterior's best sample, refined by least squares (the least-squares starts had stopped in a local minimum)"
        posterior_acc = round(float(np.mean(sampler.acceptance_fraction)), 3)
        # Draws kept for plots: the model's 16–84 % band at any time and frequency.
        draws = chain[rng.choice(len(chain), size=min(60, len(chain)), replace=False)]
    chi2 = float(2 * best.cost); n = len(y); dof = n - len(names)
    bestp = full(best.x)
    best_ab = a_b(best.x)
    out = {"model": f"afterglowpy {jet} jet, SimpleSpec", "z": z, "best_fit": {k: round(float(v), 4) for k, v in bestp.items()},
           **({"host_A_B": round(best_ab, 3), "host_extinction": "SMC (Pei 1992), A_B in the host frame"} if host_extinction else {}),
           "best_fit_from": best_from, "free": names, "fixed": fixed, "chi2": round(chi2, 2), "dof": dof,
           "reduced_chi2": round(chi2 / dof, 2) if dof > 0 else None, "n_points": n,
           **({"window_s": [t_min_s, t_max_s]} if (t_min_s is not None or t_max_s is not None) else {}),
           "bands": sorted({p[4] for p in pts}), **({"binned": {"dex": bin_dex, "bands": binned}} if binned else {}),
           "physical": {"E0_erg": 10 ** bestp["log10_E0"], "n0_cm3": 10 ** bestp["log10_n0"],
                        "eps_e": 10 ** bestp["log10_eps_e"], "eps_B": 10 ** bestp["log10_eps_B"]}}
    bnd = {**BOUNDS, "host_A_B": HOST_BOUNDS}
    at_bound = [k for k, v in zip(names, best.x) if min(v - bnd[k][0], bnd[k][1] - v) < 1e-3 * (bnd[k][1] - bnd[k][0])]
    if at_bound:
        out["at_bound"] = at_bound
    if posterior_out:
        out["posterior"] = posterior_out
        out["acceptance"] = posterior_acc
        if lsq_outside and best_from == "bounded least squares":
            out["note"] = f"the least-squares best fit lies outside the posterior's 16–84 % range for {', '.join(lsq_outside)}: the likelihood may have several modes; quote the posterior"
    if dof > 0 and chi2 / dof > 2:
        out["fit_quality"] = f"χ²/dof = {chi2 / dof:.2f}: the model or the errors do not describe the data well (calibration offsets between telescopes, host extinction, or physics not in the model); posterior intervals are too narrow"
    out["seconds"] = round(time.time() - t0, 1)

    def model(t_s, nu_hz):
        return model_flux_mjy(bestp, z, t_s, nu_hz, jet) * host_factor(nu_hz, z, best_ab)

    def band(t_s, nu_hz):
        """16th and 84th percentile of the posterior's model flux density (mJy) at these times / frequencies."""
        fs = np.array([model_flux_mjy(full(x), z, t_s, nu_hz, jet) * host_factor(nu_hz, z, a_b(x)) for x in draws])
        return np.percentile(fs, 16, axis=0), np.percentile(fs, 84, axis=0)

    def predict(band, tt):
        f = model([tt], [band_frequency(band)])[0]
        return mjy_to_mag(f)[0] if f > 0 else float("nan")
    conflicts = []
    for tt, nn, f, _, b, src in lims:
        fm = model([tt], [nn])[0]
        if fm > f:
            conflicts.append({"band": b, "t_s": tt, "limit_mjy": f, "model_mjy": float(fm), "source": src})
    return {"fit": out, "points_used": [{"t_s": p[0], "band": p[4], "flux_mjy": p[2], "source": p[5]} for p in pts],
            **({"limits_in_conflict": conflicts} if conflicts else {}),
            **({"skipped_bands": sorted(skipped)} if skipped else {}),
            "_predict": predict,
            # Model flux density (mJy) at any times (s) and frequencies (Hz): flux-density plots and spectra use it.
            "_model": model,
            **({"_band": band} if posterior else {}),
            "method": "afterglowpy (Ryan et al. 2020) forward-shock model; bounded least squares in log10 flux"
                      + ("; emcee (Foreman-Mackey et al. 2013) flat priors in the bounds" if posterior else "")
                      + "; see starithm_toolkit.afterglow docstring for what is not modelled"}
