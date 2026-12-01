"""Cut the stitched Kepler-9 long-cadence light curve into per-transit
segments for the TTV/TIV example, and generate the config + params files.

Segmentation tracks each planet's drifting O-C epoch by epoch: predict the
next mid-time from the last FOUND one plus the period (Kepler-9's O-C
reaches day level over the mission, so a fixed linear ephemeris would walk
out of any reasonable search window), locate the dip as the minimum of a
box-smoothed flux within +-0.8 d, and cut a +-0.5 d window normalized by
its own out-of-transit median.  Windows where the two planets' transits
overlap are skipped (a segment must belong to ONE planet's family).

Run from examples/kepler9 after the download step wrote kepler9_lc.npy.
"""

import numpy as np

# Holman et al. 2010 starting ephemerides (BJD_TDB); only the FIRST
# prediction uses them -- every later epoch continues from the found dips.
EPHEM = {"b": (2455073.434, 19.2432), "c": (2455170.55, 38.9087)}
DUR = {"b": 0.171, "c": 0.205}  # ~T14 [d]
SEARCH = 0.8  # dip search half-window [d]
WINDOW = 0.35  # segment half-window [d]
MIN_PTS = 30

lc = np.load("kepler9_lc.npy")
t, f, e = lc[:, 0], lc[:, 1], lc[:, 2]
ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (e > 0)
t, f, e = t[ok], f[ok], e[ok]


# expected transit depths (fractional) for the dip physical exam
DEPTH = {"b": 0.0053, "c": 0.0065}


def find_dip(center, dur, depth_expect, exclude=None):
    """Locate a transit near ``center`` and give it a physical exam:
    the candidate must have depth SNR >= 8 AND a measured depth within
    [0.4, 2.2]x the planet's expected depth.  The first Kepler-9 c pass
    accepted smoothed-noise minima and residual b features; six of its
    eight segments contained no c transit at all (posterior ttv flat
    over the prior)."""
    m = np.abs(t - center) <= SEARCH
    if exclude is not None:
        near = np.min(np.abs(t[m][:, None] - exclude[None, :]), axis=1)
        keep = near > 0.15
        idx = np.flatnonzero(m)[keep]
        m = np.zeros_like(m)
        m[idx] = True
    if m.sum() < MIN_PTS:
        return None
    ts, fs, es = t[m], f[m], e[m]
    k = max(3, int(round(0.5 * dur / np.median(np.diff(ts)))))
    kern = np.ones(k) / k
    sm = np.convolve(fs - np.median(fs), kern, mode="same")
    tmid = ts[np.argmin(sm)]
    if abs(tmid - center) > SEARCH - 0.1:
        return None
    # physical exam: in-transit vs out-of-transit depth and its SNR
    in_t = np.abs(ts - tmid) < 0.4 * dur
    oot = np.abs(ts - tmid) > 0.75 * dur
    if in_t.sum() < 4 or oot.sum() < 8:
        return None
    depth = np.median(fs[oot]) - np.median(fs[in_t])
    snr = depth / (np.median(es) / np.sqrt(in_t.sum()))
    if snr < 3.0:
        return None  # not even a candidate: keep searching, no lock
    ok = snr >= 8.0 and (0.4 * depth_expect < depth < 2.2 * depth_expect)
    return tmid, ok


mids = {}
for pl in ("b", "c"):  # b FIRST: its transits are masked while tracking c
    t0, per = EPHEM[pl]
    exclude = mids["b"] if pl == "c" else None
    found = []
    anchor = None  # last CANDIDATE mid (lock), exam pass or not
    p_loc = per  # running local period; O-C slopes reach hours/epoch
    pred = t0
    while pred < t.max() + p_loc:
        if pred > t.min():
            hit = find_dip(pred, DUR[pl], DEPTH[pl], exclude=exclude)
            if hit is not None:
                tmid, ok = hit
                if anchor is not None:
                    gap = max(1, int(round((tmid - anchor) / p_loc)))
                    p_new = 0.5 * p_loc + 0.5 * (tmid - anchor) / gap
                    # clamp: the osculating period wanders < 1% -- a
                    # bigger jump means the tracker latched onto the
                    # wrong dip
                    if abs(p_new - per) < 0.01 * per:
                        p_loc = p_new
                anchor = tmid  # the LOCK follows every candidate...
                if ok:
                    found.append(tmid)  # ...but only exam passes ship
                pred = tmid + p_loc
                continue
        pred = pred + p_loc
    found = np.array(found)
    # smoothness veto: a real resonant O-C drifts by << 8 h between
    # NEIGHBORING epochs; a lone point jumping farther is a mis-lock
    if len(found) > 4:
        d = np.diff(found)
        p_est = np.median(d / np.round(d / per))
        ep = np.concatenate([[0.0], np.cumsum(np.round(d / p_est))])
        A = np.column_stack([np.ones_like(ep), ep])
        beta, *_ = np.linalg.lstsq(A, found, rcond=None)
        oc = found - A @ beta
        keep = np.ones(len(found), dtype=bool)
        for j in range(len(found)):
            others = np.delete(np.arange(len(found)), j)
            jn = others[np.argmin(np.abs(ep[others] - ep[j]))]
            rate = abs(oc[j] - oc[jn]) / max(abs(ep[j] - ep[jn]), 1)
            if rate > 8.0 / 24.0:
                keep[j] = False
        if (~keep).sum():
            print(f"planet {pl}: smoothness veto drops {(~keep).sum()}")
        found = found[keep]
    mids[pl] = np.array(found)
    print(f"planet {pl}: {len(found)} transits located")

# drop overlapping segments (each file must belong to one planet family)
segs = []
for pl in ("b", "c"):
    other = "c" if pl == "b" else "b"
    for mid in mids[pl]:
        if np.any(np.abs(mids[other] - mid) < WINDOW + 0.6 * DUR[other]):
            continue
        m = np.abs(t - mid) <= WINDOW
        if m.sum() < MIN_PTS:
            continue
        oot = m & (np.abs(t - mid) > 0.75 * DUR[pl])
        if oot.sum() < 10:
            continue
        base = np.median(f[oot])
        segs.append((pl, mid, t[m], f[m] / base, e[m] / base))

print(f"{len(segs)} clean segments (overlaps and short windows dropped)")

entries = []
for pl, mid, ts, fs, es in segs:
    name = f"{pl}{int(round(mid - 2454900)):04d}"
    fname = f"seg_{name}.dat"
    # detrend covariates (EXOFASTv2 example convention): a linear and a
    # quadratic term in time about the segment centre -- stellar
    # variability and drifts across a +-0.35 d window reach 1e-3 and a
    # residual slope through a transit BIASES its fitted mid-time, which
    # is the one number a TTV segment exists to measure.  The transit
    # component whitens the columns and fits one coefficient each per
    # segment (block-diagonal, never shared across files).
    dt_c = ts - mid
    np.savetxt(
        fname,
        np.column_stack([ts, fs, es, dt_c, dt_c**2]),
        fmt="%.8f",
    )
    entries.append((pl, name, fname))

with open("kepler9_ttv.yaml", "w") as fh:
    fh.write(
        """# Kepler-9 b/c -- the classic resonant TTV pair (Holman et al. 2010).
# Every transit is its own segment with a per-file timing offset (ttv:)
# and inclination offset (tiv:) attributed to its planet; the
# anti-correlated O-C sawtooth of the 2:1 pair is the validation target.
# Long-cadence smearing: exptime 29.4 min, ninterp 10.

run:
  name: "kepler9_ttv"

prefix: "fitresults_ttv/Kepler-9"

star:
  - name: "A"
    mist: False

planet:
  - {name: "b"}
  - {name: "c", orbit_ndx: 1}

orbit:
  - {name: "b", primary: ["A"], companion: ["b"]}
  - {name: "c", primary: ["A"], companion: ["c"]}

band:
  - {name: "Kepler", filter: "Kepler"}

transit:
"""
    )
    for pl, name, fname in entries:
        fh.write(
            f'  - {{name: "{name}", file: "{fname}", band: "Kepler", '
            f'exptime: 29.4244, ninterp: 10, ttv: {pl}, tiv: {pl}}}\n'
        )
    fh.write(
        """
parameter_file: "kepler9_ttv.params.yaml"

sampler:
  method: numpyro
  tune: 1000
  draws: 1000
  chains: 4
  cores: 4
  jitter: True
  target_accept: 0.9
  recompute_trace: True
"""
    )

with open("kepler9_ttv.params.yaml", "w") as fh:
    fh.write(
        f"""# Kepler-9 starting values (Holman et al. 2010 / Havel et al. 2011
# neighborhood); sigma = Gaussian prior width, 0 pins.  No SED/MIST here,
# so the stellar fundamentals carry priors.

star.A.radius:  {{initval: 0.96, sigma: 0.05}}
star.A.teff:    {{initval: 5777, sigma: 100}}
star.A.feh:     {{initval: 0.12, sigma: 0.1}}
star.A.logmass: {{initval: 0.028, sigma: 0.02}}

planet.b.radius: {{initval: 0.84}}
planet.b.mass:   {{initval: 0.25}}
planet.b.p:      {{initval: 0.077}}
planet.c.radius: {{initval: 0.82}}
planet.c.mass:   {{initval: 0.17}}
planet.c.p:      {{initval: 0.0755}}

orbit.b.period: {{initval: {EPHEM["b"][1]}}}
orbit.b.tc:     {{initval: {mids["b"][0]:.5f}}}
orbit.b.cosi:   {{initval: 0.012}}
orbit.b.secosw: {{initval: 0.0, sigma: 0}}
orbit.b.sesinw: {{initval: 0.0, sigma: 0}}
orbit.c.period: {{initval: {EPHEM["c"][1]}}}
orbit.c.tc:     {{initval: {mids["c"][0]:.5f}}}
orbit.c.cosi:   {{initval: 0.010}}
orbit.c.secosw: {{initval: 0.0, sigma: 0}}
orbit.c.sesinw: {{initval: 0.0, sigma: 0}}

band.Kepler.q1: {{initval: 0.36}}
band.Kepler.q2: {{initval: 0.32}}
"""
    )

ephem_fit = {}
for pl in ("b", "c"):
    m = mids[pl]
    # Robust epoch numbering: consecutive gaps are within a few percent
    # of one period each, so cumulative rounded gap counts are exact --
    # numbering against the literature period would drift by whole
    # epochs over the mission (c's true mean period is 0.26 d off).
    d = np.diff(m)
    p_est = np.median(d / np.round(d / EPHEM[pl][1]))
    ep = np.concatenate([[0.0], np.cumsum(np.round(d / p_est))])
    A = np.column_stack([np.ones_like(ep), ep])
    beta, *_ = np.linalg.lstsq(A, m, rcond=None)
    ephem_fit[pl] = (beta[0], beta[1])
    oc = (m - A @ beta) * 24 * 60
    print(
        f"planet {pl}: O-C span {oc.min():+.1f}..{oc.max():+.1f} min "
        f"(P_fit={beta[1]:.5f} d)"
    )
# rewrite the ephemeris initvals with the lstsq line: the ttv penalty
# numbers its integer epochs from these, so they should be the family's
# own best straight line, not the literature guess
import re as _re
ptxt = open("kepler9_ttv.params.yaml").read()
for pl in ("b", "c"):
    t0f, pf = ephem_fit[pl]
    ptxt = _re.sub(rf"orbit\.{pl}\.period: \{{initval: [0-9.]+\}}",
                   f"orbit.{pl}.period: {{initval: {pf:.6f}}}", ptxt)
    ptxt = _re.sub(rf"orbit\.{pl}\.tc:     \{{initval: [0-9.]+\}}",
                   f"orbit.{pl}.tc:     {{initval: {t0f:.5f}}}", ptxt)
open("kepler9_ttv.params.yaml", "w").write(ptxt)
print("params ephemerides set to the lstsq fit")

# Per-segment ttv STARTING VALUES from the located dips: with ttv = 0 a
# late-epoch model transit sits days outside its +-0.35 d segment -- the
# likelihood is locally FLAT in that ttv (no gradient) while the
# linear-ephemeris penalty pulls toward 0, so NUTS would never find the
# transit.  Seeding each ttv at (found mid) - (lstsq ephemeris) starts
# every segment with its transit in the window; the sampler refines from
# there.  Data-driven start values, the same channel as the baseline
# median hints.
lines = ["", "# per-segment TTV starting values (found mid - linear ephemeris)"]
for pl, mid, ts, _, _ in segs:
    t0f, pf = ephem_fit[pl]
    epoch = np.round((mid - t0f) / pf)
    ttv0 = mid - (t0f + epoch * pf)
    name = f"{pl}{int(round(mid - 2454900)):04d}"
    lines.append(f"transit.{name}.ttv: {{initval: {ttv0:+.5f}}}")
with open("kepler9_ttv.params.yaml", "a") as fh:
    fh.write("\n".join(lines) + "\n")
print(f"wrote {len(segs)} per-segment ttv initvals")
