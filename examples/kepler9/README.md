# Kepler-9 b/c -- per-transit TTV/TIV example

Demonstrates the per-file transit-variation flags (`ttv:`, `tiv:`,
`tdeltav:` -- EXOFASTv2's TTV/TIV/TDELTAV) on the classic TTV system
Kepler-9 (Holman et al. 2010): two Saturn-mass planets near the 2:1
resonance whose transit times drift by *hours* over the Kepler mission
(amplitude ~550 min for b, with a ~19-min O-C wiggle for c over the
segments fit here).

Each opted-in light curve gets its own offset to the transit time
(`ttv`), inclination (`tiv`), or radius ratio (`tdeltav`), attributed to
one planet's family by name (`ttv: b`); identifiability potentials tie
each family to the global ephemeris, exactly as EXOFASTv2 penalizes its
NTRANSITSxNPLANETS flag matrix. The offsets are purely kinematic -- no
N-body dynamics is modeled; the TTVs come out as free per-segment
parameters, which is what makes the recovered O-C curve a test rather
than a prior.

## What it shows
- `ttv: b` / `tiv: b` on 16 segments of planet b and 11 of planet c
  (27 single-transit cuts of the Kepler long-cadence curve, each with
  `exptime_s: 1765.46, ninterp: 10` exposure smearing).
- Recovery of Holczer et al. (2016)'s measured transit times from the
  *photometry alone*: the fitted per-segment `ttv` values reproduce b's
  +/-550-minute sinusoid and c's O-C trend (see `check_oc_tdv.py`,
  which also converts the `tiv` posteriors to duration variations
  through each draw's own geometry).
- Two planets sharing one star and one band, with per-family TTV
  attribution (a `b` segment's offset never leaks into `c`'s family).

## Data
`seg_*.dat` are cut from the stitched Kepler long-cadence PDCSAP curve
of KIC 3323887 (quarters 1--17, MAST via lightkurve) by
`make_segments.py`: each segment is a +/-0.5 d window around one
transit, normalized by its own out-of-transit median, found by walking
the drifting ephemeris epoch to epoch (a fixed linear ephemeris would
walk out of the search window -- the O-C reaches day level).
`holczer_b.csv` / `holczer_c.csv` carry Holczer et al. (2016)'s
independently measured mid-times for the comparison plot.

## Run
```bash
cd examples/kepler9
exozippy kepler9.yaml
python check_oc_tdv.py   # O-C + duration-variation comparison vs Holczer+2016
```

`kepler9.params.yaml` seeds every parameter (including the 54 per-segment
ttv/tiv offsets) at the MAP of a previous fit of the same config, so the
run starts in the right basin; the per-segment seeds were found by
`make_segments.py` from the dip positions (mid minus linear ephemeris),
not copied from Holczer.

## Notes
- `tdeltav` (per-segment depth variation) is deliberately NOT enabled
  here. Kepler-9 b transits near-grazing (its cosi posterior piles
  against the bound), and in a grazing geometry the depth is set largely
  by the impact parameter -- so per-segment `tiv` and `tdeltav` become
  nearly degenerate and jointly unidentifiable. For such systems enable
  one or the other, not both. The `tdeltav` machinery itself is
  exercised by `tests/test_transit_variation.py`.
- No SED/MIST here: the stellar fundamentals carry Gaussian priors
  (Holman et al. 2010 / Havel et al. 2011 neighborhood), so the example
  isolates the transit-variation machinery.
- The `ttv` family is exactly degenerate with tc/period along a soft
  near-linear direction that a diagonal mass matrix cannot follow -- the
  shipped `dense_mass: true` (numpyro full-rank adaptation) is what makes
  this fit converge: with it, every `ttv` element reaches ESS > 4000 and
  Rhat = 1.00 (4 chains, 3000+5000).  The one exception is `tiv` on the
  near-grazing segment b0867, whose chord-position posterior is genuinely
  multimodal (ESS ~85, Rhat ~1.03); the remaining divergences cluster at
  the grazing edge of cosi for the same geometric reason.  Neither
  affects the O-C shape, which matches Holczer et al. (2016) to an RMS
  of 0.8 (b) / 1.1 (c) minutes.
