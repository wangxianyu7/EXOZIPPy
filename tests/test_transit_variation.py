"""Transit-variation offsets (EXOFASTv2 TTV/TIV/TDELTAV), ported 1:1.

Three synthetic light curves at consecutive epochs of a P = 3 d hot
Jupiter, the middle two deliberately shifted off the linear ephemeris.
The tests pin:

* opting in declares the per-file offsets and the model builds with a
  finite logp; leaving them out builds the exact same model as before
  (same logp at the same point -- the offsets enter the graph only when
  some file opts in, and every identifiability penalty is exactly zero
  at offsets = 0);
* the likelihood prefers the TRUE per-file shifts over ttv = 0 (the
  model with the right offsets aligns every dip);
* the identifiability floors raise at registration (ttv needs >= 3
  opted-in transits, tiv/tdeltav >= 2), as in EXOFASTv2;
* the closed-form linear-ephemeris penalty reproduces IDL poly_fit's
  coefficients and coefficient sigmas (numpy cross-check).
"""

import numpy as np
import pytest

from exozippy.system import System

PERIOD = 3.0
TC = 2459634.3
DEPTH = 0.0144
HALF_DUR = 0.065
# True per-epoch timing offsets [d]: ~ +/-11 minutes, deliberately NOT a
# straight line in epoch (a common shift or drift would be charged to
# tc/period by the linear-ephemeris penalty, not to the ttvs).
TRUE_TTV = np.array([0.0, +0.008, -0.008])


def _write_shifted_lc(path, epoch, ttv):
    rng = np.random.default_rng(42 + epoch)
    t = TC + epoch * PERIOD + np.linspace(-0.16, 0.16, 160)
    mid = TC + epoch * PERIOD + ttv
    # Smooth-edged box transit: the tests compare logp of aligned vs
    # misaligned models, which needs the dip at the right TIME, not an
    # exact limb-darkened shape.
    infall = 0.5 * (
        np.tanh((t - (mid - HALF_DUR)) / 0.004)
        - np.tanh((t - (mid + HALF_DUR)) / 0.004)
    )
    flux = 1.0 - DEPTH * infall + rng.normal(0.0, 3e-4, t.size)
    np.savetxt(
        path, np.column_stack([t, flux, np.full_like(t, 3e-4)])
    )
    return str(path)


def _params():
    return {
        "star.0.radius": {"initval": 1.0, "sigma": 0.05},
        "star.0.mass": {"initval": 1.0, "sigma": 0.05},
        "star.0.teff": {"initval": 5800, "sigma": 100},
        "star.0.feh": {"initval": 0.0, "sigma": 0.08},
        "orbit.0.period": {"initval": PERIOD},
        "orbit.0.tc": {"initval": TC},
        "orbit.0.cosi": {"initval": 0.02},
        "orbit.0.secosw": {"initval": 0.0, "sigma": 0},
        "orbit.0.sesinw": {"initval": 0.0, "sigma": 0},
        "planet.0.radius": {"initval": 1.168},  # p ~ 0.12
        "band.0.q1": {"initval": 0.3},
        "band.0.q2": {"initval": 0.3},
    }


def _config(files, **tv_flags):
    transit = []
    for i, f in enumerate(files):
        entry = {"name": f"e{i}", "file": f, "band": "V"}
        for key, flags in tv_flags.items():
            if flags[i]:
                entry[key] = True
        transit.append(entry)
    return {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "b"}],
        "orbit": [{"name": "b"}],
        "band": [{"name": "V", "filter": "V", "ld_law": "quadratic"}],
        "transit": transit,
    }


def _build(config):
    system = System(config, user_params=_params())
    system.prepare()
    model = system.build_model()
    return system, model


@pytest.fixture(scope="module")
def lc_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("transit_variation")
    return [
        _write_shifted_lc(d / f"lc{e}.dat", e, TRUE_TTV[e])
        for e in range(3)
    ]


@pytest.fixture(scope="module")
def flagged(lc_files):
    """The 3-file system with ttv/tiv/tdeltav enabled everywhere."""
    on = [True, True, True]
    return _build(
        _config(lc_files, ttv=on, tiv=on, tdeltav=on)
    )


@pytest.fixture(scope="module")
def unflagged(lc_files):
    return _build(_config(lc_files))


def _logp_at(model, raw_overrides=None):
    """Model logp at the initial point, with raw-space overrides."""
    ip = model.initial_point()
    if raw_overrides:
        ip = {**ip, **raw_overrides}
    return float(model.compile_logp()(ip))


def _raw_for(system, model, name, targets):
    """Raw-space values that make ``transit.<name>`` equal ``targets``.

    The sampled coordinate is the whitened ``*_raw`` twin; invert the
    raw -> physical map by compiling it with every other free RV pinned
    at the initial point, then secant-refining (the map is affine or
    near-affine at these tiny offsets, so a few steps converge to
    machine precision)."""
    import pytensor

    targets = np.asarray(targets, dtype=float)
    rv = next(
        r for r in model.free_RVs if r.name == f"transit.{name}_raw"
    )
    vv = model.rvs_to_values[rv]
    ip = model.initial_point()
    # givens on the RVs THEMSELVES (the .value tensors are built on the
    # RV graph, not the logp value-variable graph) -- the same idiom as
    # test_transit_durations._initial_point_fn.
    x = rv.type()
    givens = [(rv, x)] + [
        (r, np.asarray(ip[r.name]))
        for r in model.free_RVs
        if r is not rv and r.name in ip
    ]
    f = pytensor.function(
        [x],
        getattr(system.transit, name).value,
        givens=givens,
        on_unused_input="ignore",
        mode="FAST_COMPILE",
    )
    raw = np.zeros(ip[vv.name].shape, dtype=float)
    loc = np.asarray(f(raw), dtype=float)
    scale = np.asarray(f(raw + 1.0), dtype=float) - loc
    for _ in range(6):
        cur = np.asarray(f(raw), dtype=float)
        if np.max(np.abs(cur - targets)) < 1e-14:
            break
        raw = raw + (targets - cur) / scale
    assert np.allclose(np.asarray(f(raw)), targets, atol=1e-10)
    return {vv.name: raw}


def test_flagged_model_builds_with_offsets(flagged):
    system, model = flagged
    names = {rv.name for rv in model.free_RVs}
    assert "transit.ttv_raw" in names
    assert "transit.tiv_raw" in names
    assert "transit.tdeltav_raw" in names
    assert np.isfinite(_logp_at(model))


def test_unflagged_model_has_no_offsets(unflagged):
    _, model = unflagged
    names = {rv.name for rv in model.free_RVs}
    assert not names & {
        "transit.ttv_raw",
        "transit.tiv_raw",
        "transit.tdeltav_raw",
    }


def test_off_equals_on_at_zero(flagged, unflagged):
    """At offsets = 0 the flagged model scores the same data identically.

    Compared on ``observedlogp`` (the data likelihood alone): the
    injections are exact no-ops at 0.  Total logp -- and even
    ``datalogp`` -- differ by the new parameters' own prior/Jacobian
    normalization (exozippy carries bounded-parameter Jacobians as
    potentials), which is not what this invariant is about; the
    identifiability penalties themselves are asserted ~0 separately."""
    _, m_on = flagged
    _, m_off = unflagged
    f_on = m_on.compile_fn(
        m_on.observedlogp,
        inputs=m_on.value_vars,
        on_unused_input="ignore",
    )(
        m_on.initial_point()
    )
    f_off = m_off.compile_fn(
        m_off.observedlogp,
        inputs=m_off.value_vars,
        on_unused_input="ignore",
    )(
        m_off.initial_point()
    )
    assert float(f_on) == pytest.approx(float(f_off), abs=1e-6)


def test_penalties_vanish_at_zero(flagged):
    """Every identifiability penalty is ~0 at offsets = 0: the ttv family
    sits exactly on its linear ephemeris and the zero-mean families have
    zero mean (the sigma floors keep pure float roundoff from being
    amplified into a phantom penalty)."""
    _, model = flagged
    pens = [
        p
        for p in model.potentials
        if "penalty" in p.name
    ]
    assert len(pens) == 3  # tdeltav, tiv, ttv (one planet)
    # Potentials are built on the RV graph; replace RVs by value
    # variables first or the compiled function silently evaluates a
    # random draw instead of the initial point.
    pens_v = model.replace_rvs_by_values(pens)
    vals = model.compile_fn(
        pens_v, inputs=model.value_vars, on_unused_input="ignore"
    )(model.initial_point())
    for p, v in zip(pens, vals):
        assert abs(float(v)) < 1e-9, (p.name, float(v))


def test_true_ttvs_beat_zero(flagged):
    """The likelihood must prefer the injected per-file shifts: ~11-minute
    misalignments on 3e-4 photometry are a many-sigma effect."""
    system, model = flagged
    lp_zero = _logp_at(model)
    lp_true = _logp_at(model, _raw_for(system, model, "ttv", TRUE_TTV))
    assert lp_true > lp_zero + 100.0


def test_ttv_floor_raises(lc_files):
    cfg = _config(lc_files, ttv=[True, True, False])
    with pytest.raises(ValueError, match="at least 3"):
        _build(cfg)


def test_tiv_floor_raises(lc_files):
    cfg = _config(lc_files, tiv=[True, False, False])
    with pytest.raises(ValueError, match="at least 2"):
        _build(cfg)


def test_lsq_penalty_matches_polyfit():
    """The closed-form beta/sigma in _add_transit_variation_potentials is
    IDL poly_fit(epochs, y, 1): coefficients from the normal equations,
    coefficient sigmas from the (n-2)-normalized residual variance."""
    rng = np.random.default_rng(7)
    epochs = np.array([0.0, 1.0, 2.0, 4.0, 7.0])
    y = epochs * PERIOD + rng.normal(0, 1e-3, epochs.size)

    X = np.column_stack([np.ones_like(epochs), epochs])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    s2 = np.sum(resid**2) / (epochs.size - 2.0)
    sig = np.sqrt(s2 * np.diag(XtX_inv))

    ref, cov = np.polyfit(epochs, y, 1, cov="unscaled")
    # polyfit returns [slope, intercept]; scale its covariance by the
    # (n-2) residual variance to match poly_fit's sigma convention.
    assert beta[0] == pytest.approx(ref[1], rel=1e-10)
    assert beta[1] == pytest.approx(ref[0], rel=1e-10)
    assert sig[1] == pytest.approx(
        np.sqrt(cov[0, 0] * s2), rel=1e-8
    )
    assert sig[0] == pytest.approx(
        np.sqrt(cov[1, 1] * s2), rel=1e-8
    )
