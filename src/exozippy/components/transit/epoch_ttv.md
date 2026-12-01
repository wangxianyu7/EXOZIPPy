# Epoch-indexed TTV (design, feature/EpochTTV)

Status: design. Builds on the per-file TTV/TIV/TDELTAV of
feature/TransitVariation, which stays as-is (it is the EXOFASTv2
semantics, one transit per file, offset indexed by file).

## Why

The per-file scheme requires cutting a long light curve into
one-transit files. That is faithful to EXOFASTv2, but it breaks GP
noise modeling at the root:

* the transit GP is per file (one celerite2 marginal per curve, see
  `_compile_gp_plotters`), so each ~1-day segment gets its own
  independent GP whose hyperparameters cannot be estimated from a
  window shorter than any stellar-rotation kernel's timescale;
* the out-of-transit data BETWEEN transits -- the part that actually
  constrains stellar variability -- is discarded at the cut;
* correlation across segment boundaries is structurally zero.

For an active star (TESS targets, spot modulation) TTV + GP therefore
needs the un-cut curve: one file, one likelihood, one GP over the whole
(optionally transit-window-cropped) series -- celerite2 is O(N) on a
gappy time axis, so cropping keeps the cost down without fragmenting
the GP. Reference implementation of the UX: allesfitter/allesfast
(`fit_ttvs` + `fast_fit_width`; auto window detection in
`setup_ttv_fit`, per-epoch params `b_ttv_transit_N`, vector-t0
PyTransit evaluation). Note its limits: single-companion fast path,
degeneracy handled by narrow uniform priors instead of penalties.

## Design

New per-file transit keys (mutually exclusive with `ttv:` on the same
file):

```yaml
transit:
- {file: kepler_lc.dat, band: Kepler, exptime_s: 1765.46,
   ttv_epochs: b, window: 0.5, crop: true}
```

* At graph-build time, walk the seed ephemeris epoch to epoch (the
  drifting-ephemeris walk of examples/kepler9/make_segments.py -- a
  fixed linear ephemeris walks out of the window when O-C reaches day
  level) and assign every in-window point an epoch index; build
  `epoch_map` (per-point, like `inst_map`) and the integer epoch list.
* `ttv` vector length = number of observed transits of that family in
  the file (not number of files). Same for `tiv`/`tdeltav` epoch
  variants if wanted later; ttv first.
* `crop: true` drops points outside every window before the data enter
  the graph (gradient cost), default false.
* Identifiability: the existing linear-ephemeris penalty applies
  verbatim -- epochs are now known integers instead of being inferred
  from file mid-times, which is cleaner than the per-file path.

## The one real surgery

Today ttv shifts the FILE's time axis once, before the orbit solve
(`t = t - self.ttv.value[inst_map_t]`), so every planet in the file
shares the shift -- correct for the per-file/EXOFASTv2 semantics,
wrong per epoch: planet b's epoch-n offset must not move planet c's
model. The gather has to move inside the planet loop: each planet p
solves its orbit on `t - ttv_p[epoch_map_p]`. The orbit solve
currently broadcasts one time axis across planets; giving it a
per-planet axis is the risky edit, and the no-TTV graph must stay
byte-identical (gate on `any(fit_epoch_ttv)` exactly as the per-file
flags gate today).

Overlapping windows (b and c transiting at once) are then naturally
correct: a point can carry an epoch index for each family.

## Test oracle

tests/test_transit_variation.py's 3-file fixture, re-cut as ONE file
with 3 transits and `ttv_epochs:`: the per-file and per-epoch fits
must give the same posterior (same likelihood, different indexing).
Strong, cheap, and regression-proof. Add one overlapping-window
2-planet case, which the per-file scheme cannot express.
