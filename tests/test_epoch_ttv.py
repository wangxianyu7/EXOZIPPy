"""Epoch-indexed TTV (`ttv_epochs:`) on an un-cut light curve.

The same three synthetic transits as test_transit_variation.py, but
written as ONE file: the per-file scheme (`ttv:`, one offset per file,
three files) and the epoch scheme (`ttv_epochs:`, one offset per
detected transit, one file) describe the same data with the same number
of timing degrees of freedom, so they must agree.  The oracle is the
logp DIFFERENCE between the true offsets and zero offsets -- the
likelihood and penalty parts are construction-for-construction the
same, while the parts that legitimately differ (three baseline/jitter
priors vs one) cancel in the difference.

Also pinned here: the drifting-ephemeris walk itself (epoch.py) --
epoch numbers, dip-center seeds, gap behavior -- and that the walk's
seeds land each epoch_ttv element near its true offset without a params
file.
"""

import numpy as np
import pytest

from exozippy.components.transit import epoch
from exozippy.system import System

from test_transit_variation import (
    PERIOD,
    TC,
    TRUE_TTV,
    _config,
    _params,
    _raw_for,
    _write_shifted_lc,
)


def _write_joint_lc(path, d):
    """The 3 per-epoch curves of test_transit_variation, as ONE file."""
    parts = []
    for e in range(3):
        f = _write_shifted_lc(d / f"part{e}.dat", e, TRUE_TTV[e])
        parts.append(np.loadtxt(f))
    arr = np.concatenate(parts, axis=0)
    np.savetxt(path, arr)
    return str(path)


def _build(config):
    """Build with baseline/jitter PINNED identically in every file.

    The equivalence oracle compares the per-file and the single-file
    build, whose data-driven baseline hints differ (each file's own
    median vs the joint median) -- a real, tiny (1e-6 relative) model
    difference that is not what this file tests.  Pinning baseline = 1
    and jitter = 0 in both builds makes the likelihoods equal
    construction-for-construction.
    """
    params = dict(_params())
    for i in range(len(config["transit"])):
        params[f"transit.{i}.baseline"] = {"initval": 1.0, "sigma": 0}
        params[f"transit.{i}.jitter_variance"] = {
            "initval": 0.0,
            "sigma": 0,
        }
    system = System(config, user_params=params)
    system.prepare()
    model = system.build_model()
    return system, model


def _logp_at(model, raw_overrides=None):
    ip = model.initial_point()
    if raw_overrides:
        ip = {**ip, **raw_overrides}
    return float(model.compile_logp()(ip))


@pytest.fixture(scope="module")
def joint_file(tmp_path_factory):
    d = tmp_path_factory.mktemp("epoch_ttv")
    return _write_joint_lc(d / "joint.dat", d)


@pytest.fixture(scope="module")
def epoch_build(joint_file):
    cfg = _config([joint_file])
    cfg["transit"][0]["ttv_epochs"] = True
    cfg["transit"][0]["ttv_window"] = 0.25
    return _build(cfg)


@pytest.fixture(scope="module")
def perfile_build(tmp_path_factory):
    d = tmp_path_factory.mktemp("epoch_ttv_ref")
    files = [
        _write_shifted_lc(d / f"lc{e}.dat", e, TRUE_TTV[e])
        for e in range(3)
    ]
    return _build(_config(files, ttv=[True, True, True]))


# ---------------------------------------------------------------- walk


def test_walk_finds_the_transits(joint_file):
    t, flux, _err = np.loadtxt(joint_file).T
    found = epoch.assign_epochs(t, flux, TC, PERIOD, window=0.25)
    assert [n for n, _c, _o in found] == [0, 1, 2]
    offs = np.array([o for _n, _c, o in found])
    # The dip-center seeds must land within a minute of the truth.
    assert np.max(np.abs(offs - TRUE_TTV)) < 1.0 / 1440.0


def test_walk_skips_gaps_without_losing_the_drift(joint_file):
    t, flux, _err = np.loadtxt(joint_file).T
    # Remove the middle transit's window entirely: epochs 0 and 2 must
    # survive with their numbering intact (a gap teaches nothing but
    # breaks nothing).
    keep = np.abs(t - (TC + 1 * PERIOD)) > 0.5
    found = epoch.assign_epochs(t[keep], flux[keep], TC, PERIOD, 0.25)
    assert [n for n, _c, _o in found] == [0, 2]


def test_window_map_assignment():
    centers = np.array([10.0, 13.0])
    t = np.array([9.8, 10.2, 11.5, 12.9, 13.2, 20.0])
    m = epoch.window_map(t, centers, window=0.25)
    assert m.tolist() == [0, 0, -1, 1, 1, -1]


# --------------------------------------------------------------- build


def test_epoch_model_builds_with_seeded_elements(epoch_build):
    system, model = epoch_build
    tr = system.transit
    assert len(tr._epoch_elements) == 3
    assert [e[2] for e in tr._epoch_elements] == [0, 1, 2]
    names = {rv.name for rv in model.free_RVs}
    assert "transit.epoch_ttv_raw" in names
    # Dip-center seeding: the initial point already carries the truth.
    ip = model.initial_point()
    f = _raw_for(system, model, "epoch_ttv", TRUE_TTV)
    # ... i.e. the raw initval is already (near) the raw truth.
    assert np.max(np.abs(ip["transit.epoch_ttv_raw"] - list(f.values())[0])) < 0.5
    assert np.isfinite(_logp_at(model))


def test_mutual_exclusion_raises(joint_file):
    cfg = _config([joint_file])
    cfg["transit"][0]["ttv"] = True
    cfg["transit"][0]["ttv_epochs"] = True
    with pytest.raises(ValueError, match="mutually"):
        _build(cfg)


def test_floor_raises(tmp_path_factory):
    d = tmp_path_factory.mktemp("epoch_ttv_floor")
    # One transit only: below the 3-transit identifiability floor.
    f = _write_shifted_lc(d / "lone.dat", 0, 0.0)
    cfg = _config([f])
    cfg["transit"][0]["ttv_epochs"] = True
    with pytest.raises(ValueError, match="at least 3"):
        _build(cfg)


# --------------------------------------------------------- equivalence


def test_epoch_matches_perfile_delta_logp(epoch_build, perfile_build):
    """The two schemes agree on what the timing offsets buy.

    logp(true offsets) - logp(zero offsets) must match between the
    per-file and the epoch build: same data, same likelihood math, same
    penalty; the constant extra prior terms (three baselines/jitters vs
    one) cancel in each build's own difference.
    """
    e_sys, e_model = epoch_build
    p_sys, p_model = perfile_build
    d_epoch = _logp_at(
        e_model, _raw_for(e_sys, e_model, "epoch_ttv", TRUE_TTV)
    ) - _logp_at(
        e_model, _raw_for(e_sys, e_model, "epoch_ttv", np.zeros(3))
    )
    d_perfile = _logp_at(
        p_model, _raw_for(p_sys, p_model, "ttv", TRUE_TTV)
    ) - _logp_at(
        p_model, _raw_for(p_sys, p_model, "ttv", np.zeros(3))
    )
    assert d_epoch == pytest.approx(d_perfile, rel=1e-6, abs=1e-6)
    # And the offsets genuinely help: aligned beats misaligned by a lot.
    assert d_epoch > 100.0


def test_true_offsets_beat_zero(epoch_build):
    system, model = epoch_build
    lp_true = _logp_at(
        model, _raw_for(system, model, "epoch_ttv", TRUE_TTV)
    )
    lp_zero = _logp_at(
        model, _raw_for(system, model, "epoch_ttv", np.zeros(3))
    )
    assert lp_true > lp_zero
