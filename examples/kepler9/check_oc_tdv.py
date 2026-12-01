"""Kepler-9 TTV+TDV validation: line-removed O-C shapes for both planets
plus the per-segment duration-variation posteriors (tiv converted to
delta-T14 minutes through each draw's own geometry)."""

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

import arviz as az

R_JUP_SUN = 0.102763

idata = az.from_netcdf("fitresults/Kepler-9_trace.nc")
post = idata.posterior
cfg = yaml.safe_load(open("kepler9.yaml"))
names = [e["name"] for e in cfg["transit"]]
pl_of = {e["name"]: e["ttv"] for e in cfg["transit"]}
mid = np.array([float(n[1:]) + 2454900 for n in names])
P_FAM = {"b": 19.2446, "c": 39.071}
PIDX = {"b": 0, "c": 1}

flat = lambda v: post[v].values.reshape(-1, post[v].values.shape[-1])
ttv = flat("transit.ttv")
tiv = flat("transit.tiv")
cosi = flat("orbit.cosi")
period = flat("orbit.period")
b_imp = flat("planet.b")
prad = flat("planet.radius")
srad = post["star.radius"].values.reshape(-1)


def t14_days(P, ar, p, inc):
    sin_i = np.sin(inc)
    arg = np.sqrt(np.clip((1 + p) ** 2 - (ar * np.cos(inc)) ** 2, 0, None))
    return (P / np.pi) * np.arcsin(np.clip(arg / (ar * sin_i), 0, 1))


def detrend(vals, ep):
    A = np.column_stack([np.ones_like(ep), ep])
    beta, *_ = np.linalg.lstsq(A, vals, rcond=None)
    return vals - A @ beta


fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True)
for ax, pl, color in zip(axes[:2], ("b", "c"), ("tab:blue", "tab:red")):
    sel = [j for j, n in enumerate(names) if pl_of[n] == pl]
    ep = np.round((mid[sel] - mid[sel][0]) / P_FAM[pl])
    shp = np.array(
        [detrend(ttv[d, sel], ep) for d in range(0, ttv.shape[0], 5)]
    )
    med = np.median(shp, axis=0) * 1440
    lo, hi = np.percentile(shp, [16, 84], axis=0) * 1440
    print(
        f"[{pl}] TTV shape span {med.min():+.1f}..{med.max():+.1f} min, "
        f"precision ~{np.median(0.5 * (hi - lo)):.2f} min"
    )
    x = mid[sel] - 2454900
    ax.errorbar(
        x,
        med,
        yerr=[med - lo, hi - med],
        fmt="o",
        color=color,
        ms=5,
        label=f"Kepler-9 {pl} O-C (line removed)",
    )
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_ylabel("O-C [min]")
    ax.legend(loc="upper right")

ax = axes[2]
for pl, color in (("b", "tab:blue"), ("c", "tab:red")):
    sel = [j for j, n in enumerate(names) if pl_of[n] == pl]
    k = PIDX[pl]
    inc = np.arccos(cosi[:, k])
    ar = b_imp[:, k] / np.clip(cosi[:, k], 1e-6, None)
    p = prad[:, k] * R_JUP_SUN / srad
    base = t14_days(period[:, k], ar, p, inc)
    dt14 = np.array(
        [
            (
                t14_days(period[:, k], ar, p, inc + tiv[:, j])
                - base
            )
            * 1440
            for j in sel
        ]
    )  # (nseg, draws)
    med = np.median(dt14, axis=1)
    lo, hi = np.percentile(dt14, [16, 84], axis=1)
    print(
        f"[{pl}] TDV: median |dT14| = {np.median(np.abs(med)):.2f} min, "
        f"typical precision ~{np.median(0.5 * (hi - lo)):.2f} min"
    )
    ax.errorbar(
        mid[sel] - 2454900,
        med,
        yerr=[med - lo, hi - med],
        fmt="s",
        color=color,
        ms=4,
        label=f"{pl} duration variation",
    )
ax.axhline(0, color="0.6", lw=0.8)
ax.set_ylabel(r"$\Delta T_{14}$ [min]")
ax.set_xlabel("BJD - 2454900 [d]")
ax.legend(loc="upper right")
axes[0].set_title("Kepler-9 TTV + TDV (27-segment subset)")
fig.tight_layout()
fig.savefig("kepler9_oc_tdv.png", dpi=130)
print("wrote kepler9_oc_tdv.png")
