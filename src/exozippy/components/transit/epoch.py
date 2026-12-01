"""Epoch assignment for epoch-indexed TTV on an un-cut light curve.

The per-file `ttv:` flag (EXOFASTv2 semantics) gives one offset per FILE,
so a long light curve must be cut into one-transit files -- which breaks
GP noise modeling (see epoch_ttv.md).  The `ttv_epochs:` key instead
gives one offset per OBSERVED TRANSIT of one file, and the functions
here decide, in numpy at graph-build time, which transit each data point
belongs to.

The walk is the drifting-ephemeris walk of
``examples/kepler9/make_segments.py``: predict each epoch from the seed
ephemeris PLUS the running offset measured off the previous dips, so a
system whose O-C reaches day level (Kepler-9) is still found inside the
window a fixed linear ephemeris would have walked out of.

Everything here is deterministic given (t, flux, seed ephemeris,
window): the epoch set, the per-point assignment and the per-epoch seed
offsets are data, not parameters, exactly as EXOFASTv2 fixes
``ss.epochs`` at build time.
"""

import numpy as np

# A transit is only counted when its window holds at least this many
# points; fewer cannot locate a mid-time and the offset would be pure
# degeneracy with the global ephemeris.
MIN_POINTS = 5

# ... and when the window's deepest point sits at least this many
# scaled-MAD below the window's out-of-dip median.  Below that there is
# no dip to time: the "transit" may fall in a data gap.
MIN_DEPTH_MADS = 3.0

DEFAULT_WINDOW = 0.5  # days, half-width; make_segments.py's choice


def _dip_center(t_w, f_w):
    """Flux-deficit-weighted mid-time of one window, or None.

    The weight is the deficit below the window's median -- robust to the
    baseline level, and the weighted mean is exact for a symmetric dip.
    Returns None when the window holds no significant dip (gap, or the
    transit is shallower than the scatter).
    """
    med = np.median(f_w)
    mad = 1.4826 * np.median(np.abs(f_w - med)) + 1e-12
    if (med - f_w.min()) < MIN_DEPTH_MADS * mad:
        return None
    w = np.clip(med - f_w, 0.0, None)
    w[w < 1.0 * mad] = 0.0  # off-dip scatter must not drag the center
    if w.sum() <= 0:
        return None
    return float(np.sum(w * t_w) / np.sum(w))


def assign_epochs(t, flux, tc0, per0, window=DEFAULT_WINDOW):
    """Walk the drifting ephemeris over one light curve.

    Returns a list of ``(epoch, center, seed_offset)`` per detected
    transit: ``epoch`` the integer epoch on the seed ephemeris,
    ``center`` the measured dip mid-time (the window the model will use),
    ``seed_offset = center - (tc0 + epoch*per0)`` the natural initval
    for that transit's ttv element.

    The drift carried from dip to dip is what keeps a day-level O-C
    inside the window; an epoch whose window holds no detectable dip is
    skipped WITHOUT updating the drift (a gap teaches nothing).
    """
    t = np.asarray(t, dtype=float)
    flux = np.asarray(flux, dtype=float)
    order = np.argsort(t)
    t_s, f_s = t[order], flux[order]

    n_min = int(np.floor((t_s[0] - tc0) / per0))
    n_max = int(np.ceil((t_s[-1] - tc0) / per0))
    drift = 0.0
    out = []
    for n in range(n_min, n_max + 1):
        pred = tc0 + n * per0 + drift
        lo, hi = np.searchsorted(t_s, [pred - window, pred + window])
        if hi - lo < MIN_POINTS:
            continue
        center = _dip_center(t_s[lo:hi], f_s[lo:hi])
        if center is None:
            continue
        drift = center - (tc0 + n * per0)
        out.append((n, center, drift))
    return out


def window_map(t, centers, window=DEFAULT_WINDOW):
    """Per-point element index into ``centers``'s transits, -1 outside.

    Pure membership lookup, so it serves the DATA points and any
    plotting grid alike -- ``_lc_model`` is called with both.  Windows
    from ``assign_epochs`` cannot overlap within one family (consecutive
    transits are a period apart and window < period/2 is validated at
    config load), so the nearest center decides.
    """
    t = np.asarray(t, dtype=float)
    centers = np.asarray(centers, dtype=float)
    if centers.size == 0:
        return np.full(t.shape, -1, dtype=int)
    idx = np.clip(np.searchsorted(centers, t), 1, centers.size) - 1
    right = np.clip(idx + 1, 0, centers.size - 1)
    nearest = np.where(
        np.abs(centers[right] - t) < np.abs(centers[idx] - t), right, idx
    )
    inside = np.abs(t - centers[nearest]) <= window
    return np.where(inside, nearest, -1).astype(int)
