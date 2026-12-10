"""Power-law and broken power-law fits to an afterglow light curve, with emcee posteriors.

F(t) ∝ t^−α, so a magnitude decays as m_b(t) = m_b(1 d) + 2.5 α log10(t / 1 d); each band b has its own normalisation
m_b(1 d) (it also absorbs calibration differences between telescopes) and all bands share α. A broken power law has a
sharp, continuous break at t_b with α1 before and α2 after. Upper limits are not fitted; each is checked against the
fit and listed when the fit predicts the source brighter than the limit.

Fitted in y = −0.4 m (log10 flux) with Gaussian errors σ_y = 0.4 √(σ_m² + floor²). Priors: flat in every
normalisation, α in [−5, 10], log10 t_b between the 2nd and 2nd-last epoch. The Starithm MCP's fit_light_curve is the
quick least-squares version of the same model; this one gives posterior uncertainties.
"""
from __future__ import annotations

import math

import emcee
import numpy as np

DAY = 86400.0


def _arrays(table, band: str | None = None, t_min: float | None = None, t_max: float | None = None, floor: float = 0.05, default_err: float = 0.1):
    """Detections with a magnitude and a time after T0, as arrays; and the limits in the same bands."""
    pts, lims = [], []
    for r in table:
        t, m = r["t"], r["mag"]
        if t is None or m is None or not (t > 0) or m != m:
            continue
        if band and str(r["band"]).lower() != band.lower():
            continue
        if (t_min is not None and t < t_min) or (t_max is not None and t > t_max):
            continue
        b = f"{r['band']}{' (Vega)' if r['system'] == 'Vega' else ''}"
        if r["limit"]:
            lims.append((float(t), float(m), b, r["source"]))
            continue
        e = r["mag_err"] if (r["mag_err"] is not None and r["mag_err"] == r["mag_err"] and r["mag_err"] > 0) else default_err
        pts.append((float(t), float(m), math.hypot(e, floor), b, r["source"]))
    return pts, lims


def _design(x, bi, nb, xb=None):
    cols = [np.eye(nb)[bi]]
    if xb is None:
        cols.append(-x[:, None])
    else:
        cols.append(-np.minimum(x, xb)[:, None]); cols.append(-np.maximum(x - xb, 0)[:, None])
    return np.hstack(cols)


def _lsq(x, y, s, bi, nb, xb=None):
    X = _design(x, bi, nb, xb)
    w = 1 / s
    beta, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    chi2 = float(np.sum(((y - X @ beta) / s) ** 2))
    return beta, chi2


def fit_decay(table, model: str = "auto", band: str | None = None, t_min: float | None = None, t_max: float | None = None,
              nwalkers: int = 32, nsteps: int = 3000, seed: int = 1) -> dict:
    """Fit the decay. model: "power_law", "broken_power_law" or "auto" (broken only when BIC, with χ² scaled by the
    broken fit's χ²/dof, prefers it by > 6). Returns medians with 16th / 84th percentiles, χ², the points used and
    limits in conflict. Needs ≥ 3 detections at ≥ 3 distinct times."""
    pts, lims = _arrays(table, band, t_min, t_max)
    if len(pts) < 3 or len({round(math.log10(p[0]), 2) for p in pts}) < 3:
        return {"fit": None, "reason": f"only {len(pts)} usable detection(s): need ≥ 3 at ≥ 3 distinct times"}
    t = np.array([p[0] for p in pts]); y = -0.4 * np.array([p[1] for p in pts]); s = 0.4 * np.array([p[2] for p in pts])
    bands = sorted({p[3] for p in pts}); bi = np.array([bands.index(p[3]) for p in pts]); nb = len(bands)
    x = np.log10(t / DAY); n = len(t)

    beta1, chi1 = _lsq(x, y, s, bi, nb)
    best_b = None
    xs = np.sort(np.unique(x))
    if len(xs) >= 6:
        for xb in np.linspace(xs[2], xs[-3], 121):
            beta, chi = _lsq(x, y, s, bi, nb, xb)
            if best_b is None or chi < best_b[1]:
                best_b = (beta, chi, xb)
    use_broken = model == "broken_power_law"
    if model == "auto" and best_b:
        dof_b = n - (nb + 3)
        scale = max(1.0, best_b[1] / dof_b) if dof_b > 0 else 1.0
        use_broken = (chi1 - best_b[1]) / scale - 2 * math.log(n) > 6
    if use_broken and not best_b:
        return {"fit": None, "reason": "a broken power law needs ≥ 6 distinct epochs"}

    # emcee around the least-squares start.
    rng = np.random.default_rng(seed)
    lo, hi = (xs[1], xs[-2])
    def logp(theta):
        c = theta[:nb]
        if use_broken:
            a1, a2, xb = theta[nb:]
            if not (-5 < a1 < 10 and -5 < a2 < 10 and lo < xb < hi):
                return -np.inf
            model_y = c[bi] - a1 * np.minimum(x, xb) - a2 * np.maximum(x - xb, 0)
        else:
            a = theta[nb]
            if not -5 < a < 10:
                return -np.inf
            model_y = c[bi] - a * x
        return -0.5 * np.sum(((y - model_y) / s) ** 2)
    start = np.concatenate([best_b[0], [best_b[2]]]) if use_broken else beta1
    ndim = len(start)
    nw = max(nwalkers, 2 * ndim + 2)
    p0 = start + 1e-3 * rng.standard_normal((nw, ndim))
    if use_broken:
        p0[:, -1] = np.clip(p0[:, -1], lo + 1e-3, hi - 1e-3)
    sampler = emcee.EnsembleSampler(nw, ndim, logp)
    sampler.run_mcmc(p0, nsteps, progress=False)
    chain = sampler.get_chain(discard=nsteps // 3, thin=5, flat=True)
    q = lambda col: [float(v) for v in np.percentile(col, [16, 50, 84])]
    def summary(col):
        a, m, b = q(col)
        return {"median": round(m, 4), "minus": round(m - a, 4), "plus": round(b - m, 4)}
    med = np.median(chain, axis=0)
    norms = {b: round(float(med[i]) / -0.4, 3) for i, b in enumerate(bands)}
    out = {"model": "broken power law" if use_broken else "power law", "bands": bands, "mag_at_1_day": norms,
           "n_points": n, "acceptance": round(float(np.mean(sampler.acceptance_fraction)), 3)}
    if use_broken:
        out.update(alpha_1=summary(chain[:, nb]), alpha_2=summary(chain[:, nb + 1]),
                   t_break_s=summary(DAY * 10 ** chain[:, nb + 2]))
        resid_model = med[:nb][bi] - med[nb] * np.minimum(x, med[nb + 2]) - med[nb + 1] * np.maximum(x - med[nb + 2], 0)
    else:
        out.update(alpha=summary(chain[:, nb]))
        resid_model = med[:nb][bi] - med[nb] * x
    chi2 = float(np.sum(((y - resid_model) / s) ** 2)); dof = n - ndim
    out.update(chi2=round(chi2, 3), dof=dof, reduced_chi2=round(chi2 / dof, 3) if dof > 0 else None)
    # The posterior takes the reported errors at face value. When the points scatter more (χ²/dof > 1: telescopes
    # calibrate differently), widen the intervals by √(χ²/dof) for a conservative estimate (as least-squares fits do).
    if dof > 0 and chi2 / dof > 1:
        k = math.sqrt(chi2 / dof)
        out["conservative"] = {name: {"median": out[name]["median"], "minus": round(out[name]["minus"] * k, 4), "plus": round(out[name]["plus"] * k, 4)}
                               for name in ("alpha", "alpha_1", "alpha_2", "t_break_s") if name in out}
        out["conservative_note"] = f"intervals × √(χ²/dof) = × {k:.2f}: the points scatter more than their reported errors"

    def predict(bname, tt):
        i = bands.index(bname); xx = math.log10(tt / DAY)
        yy = med[i] - (med[nb] * min(xx, med[nb + 2]) + med[nb + 1] * max(xx - med[nb + 2], 0) if use_broken else med[nb] * xx)
        return yy / -0.4
    draws = chain[rng.choice(len(chain), size=min(200, len(chain)), replace=False)]

    def predict_band(bname, tt):
        """16th / 84th percentile magnitude of the posterior at time tt (s) in band bname."""
        i = bands.index(bname); xx = math.log10(tt / DAY)
        if use_broken:
            yy = draws[:, i] - (draws[:, nb] * np.minimum(xx, draws[:, nb + 2]) + draws[:, nb + 1] * np.maximum(xx - draws[:, nb + 2], 0))
        else:
            yy = draws[:, i] - draws[:, nb] * xx
        m = yy / -0.4
        return float(np.percentile(m, 16)), float(np.percentile(m, 84))
    conflicts = [{"band": b, "t_s": tt, "limit": m, "fit_predicts": round(predict(b, tt), 3), "source": src}
                 for tt, m, b, src in lims if b in bands and predict(b, tt) < m]
    return {"fit": out, "points_used": [{"t_s": p[0], "mag": p[1], "band": p[3], "source": p[4]} for p in pts],
            **({"limits_in_conflict": conflicts} if conflicts else {}),
            "_predict": predict, "_predict_band": predict_band,
            "method": "emcee (Foreman-Mackey et al. 2013) on y = -0.4 m; flat priors; see starithm_toolkit.fit docstring"}
