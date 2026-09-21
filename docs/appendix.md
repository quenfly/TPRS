# Appendix: implementation and evaluation details

This document supplements the paper. Sections 1–6 describe the code supplied here; later sections document the study evaluation, whose full datasets and evaluation scripts are not part of this small distribution.

Reference numbering follows the author’s current list: GPR2PCD [4], hyperbola recognition/fitting [15], Stolt migration [16], and gprMax [18]. This package implements TPRS, not those complete systems.

## 1. Reference library and observation construction

Six independently generated single-target responses combine diameters 14/20 mm and depths 50/100/150 mm. The numerical responses are included in `examples/reference_library.npz`. The references calibrate the method; they do not make the development layouts a held-out test set.

`observation()` interpolates signed data to 0.027 ns sampling up to 3.5 ns and removes the mean across traces. The candidate lateral spacing is 8 mm. Velocity is 0.113 m/ns. Fitting uses the nominal 25–168 mm interval; the reference energy uses 25–175 mm, both converted with t=2d/v and subsampled at stride four. P_ref is therefore not necessarily the energy of the fitting vector.

## 2. Acquisition adaptation

For each nonzero observation, apply a temporal Hann window, compute a 2048-point real FFT, sum squared magnitudes over traces and normalize each power spectrum by its maximum. Compute the median across observations. Construct the reference power summary the same way across library nodes.

Interpolate both summaries to 2049 frequency points over 0–10 GHz. The amplitude filter is sqrt((observed_power+0.001)/(reference_power+0.001)); clip to [0.25,4], smooth its logarithm with `scipy.ndimage.gaussian_filter1d`, sigma=10 bins, then exponentiate. Interpolate this filter to each reference FFT grid, multiply the reference spectra and inverse transform. It modifies templates, not the scene observations. The same algorithm is applied to simulated and measured acquisitions.

## 3. Template fitting and first supported layer

At each 50–150 mm candidate depth in 10 mm steps, evaluate both response families at lateral candidates. Reference depths are interpolated and time shifted by 2Δd/v. Each atom is paired with its Hilbert quadrature. SVD provides a two-column orthonormal block; components below 1e-8 of the leading singular value are zeroed.

Select the unblocked block with largest squared projection onto the current residual. Stop when its gain/P_ref is below 0.01 or 12 blocks have been selected. After each selection, jointly refit all selected columns by unconstrained least squares (`rcond=1e-9`). Exclude candidates within 20 mm laterally in that depth fit. Coefficients may be signed. The score Q is the reduction of squared fitting error divided by P_ref.

Fit each adapted calibration response at its known depth. The first-layer threshold is half the minimum calibration Q. Search score local maxima in increasing depth. Candidate anchors must pass the screening below; if a peak yields no accepted anchor, later peaks remain eligible. No accepted first layer returns identity weighting.

## 4. Predictive and phase checks

Trace indices modulo four define interleaved folds. Candidate discovery and adaptation use the full acquisition; the folds are internal prediction checks, not independent test acquisitions.

For each candidate, fit the full selected model to training traces, predict the held-out traces, and compare its squared error with a refit omitting that candidate's two columns. Divide the reduction by the held-out reference energy. Each candidate requires strictly positive gains in all four folds.

Fit phase is atan2(quadrature coefficient, in-phase coefficient). Compute the circular mean phase, weighted by nonnegative mean predictive gains. An anchor requires cos(candidate_phase − reference_phase)>0. Reference phase is a layer-level fitted quantity; it is not the phase of scene GT.

## 5. Conditional deeper layers

Build a shallow nuisance model from previously fitted candidates, including those rejected for window creation, with ±10 mm depth or ±8 mm lateral perturbations and both template families. Project the observation and deeper candidate columns off this model. These nuisance columns do not create protection windows.

For the reduction ΔE in residual squared energy, define g=ΔE/P_ref and c=ΔE/E_remaining. Calibrate g_min=max(0.02,1.25×maximum spurious deeper gain on single-target references). Calibrate c_min=0.5×minimum explained fraction of fitting-region energy on those references. Zero denominators return zero. The method recalculates these thresholds in `calibrate()`; its return value contains the calibration details. The evaluated simulations have g_min=0.02 and c_min approximately 0.46164–0.47087; the measured acquisition has c_min≈0.48230.

A deeper layer requires a local score peak, g≥g_min and c≥c_min, accepted anchors after phase/prediction screening, and layer-level four-fold shallow-only versus shallow-plus-new predictions. Require all fold gains positive, mean normalized gain≥g_min and mean residual coverage≥c_min. Candidate layers must be at least 30 mm below the last accepted layer. Retain one shallower neighboring score when checking local maxima at a truncated search boundary. Rejected candidates are skipped; stop after all eligible depths fail, the range is exhausted, or four layers are accepted.

The exact executable sequence is `tprs/core.py`; the shared fitting and screening code is `tprs/support.py`.

## 6. Protection and application

Cosine taper T(r) is one within inner half-width a, zero outside b, and [1+cos(π(|r|−a)/(b−a))]/2 in between. Lateral a/b=16/24 mm; depth a/b=20/28 mm. P is the pointwise maximum of separable windows. W=1−0.5(1−P), applied once to the original envelope within 25–180 mm. No support returns W=1. In the comparative imaging wrapper, nonvalid common-support pixels and the orthogonal acquisition remain unchanged.

## 7. Imaging inputs and shared comparison support

All layouts contain 20 B-scans, ten per direction. The dry-concrete examples use relative permittivity 7 and conductivity 0.005 S/m. The model domain is 0.5×0.5×0.3 m, 2 mm grid, Ricker 2 GHz source, 20 mm Tx/Rx separation, 8 mm scan step and 50 mm profile spacing. Inference consumes previously preprocessed signed scans, not raw gprMax files. Complete raw data and imaging adapters are not bundled here.

C-scan comparison uses depths 30–180 mm in 2 mm steps, 2 mm slice thickness, 2 mm grid, IDW search radius 75 mm, power 1.5 and shape factor 0.2. Orthogonal directions are fused by maximum followed by a NaN-aware 3×3 mean. Original per-profile envelope maxima define the reference normalization; weighted outputs are not independently renormalized.

CF support requires full 40 mm half-aperture, at least seven traces, valid delays within the recorded time window, depths 25–180 mm and finite CF1D/CF2D. Frequency band is 0.5–4 GHz with native FFT bins. CF evaluation also requires the calibration phase reference; this baseline implementation is not bundled. SVD removes the leading component of the signed post-background B-scan, followed by the same migration/envelope pipeline. It is not a native multiplicative gain.

## 8. Matching

Let B be the unweighted active-direction field and A the native baseline field. Interpolate B+λ(A−B), 0≤λ≤1, **before** fusion with the unchanged perpendicular field and common smoothing. λ is neither a CF exponent nor an SVD rank. If λ=1 already retains at least the desired target level, keep it; otherwise run 24 bisection iterations. Verify |achieved−desired|<1e-6 in fractional retention. The largest observed matching error is approximately 2.76e-6 percentage points. Per-layout matching records are retained in the full research archive, outside this package. Ground truth is used only for this evaluation matching.

## 9. Target and residual metrics

For a y-oriented target of radius r, transverse target half-width is r+4 mm and depth half-width r+11 mm. Along-target coordinates are 70–480 mm. At each valid along-target row, sum amplitudes in its transverse/depth window. RT is the minimum after/before ratio across rows and targets. Thus RT is not the ratio of total energy across an entire target group.

For each adjacent same-depth y-target pair with spacing s, residual-band half-width h=min(10 mm,s/2−max(radius)−4 mm). Include h≥3 mm with a 1e-10 m tolerance. Exclude target projection regions according to the supplied geometry and retain finite baseline support. Select the maximum mean baseline amplitude at sampled depths strictly below the target through 180 mm, step 2 mm. Tie-breaking is the first maximum. Every method uses the same band and selected depth. RR is the median pair amplitude ratio, then averaged equally over layouts.

The tolerance correction added eight S61 pairs and two S75 pairs. It changed mean TPRS RR from 62.53% to 62.56%, without changing inference, target retention or F. Historical and corrected values are retained in the full research archive. Baseline maxima at search boundaries are retained and labelled; they are not automatically independent deep artifact peaks.

## 10. Local separability population

The implemented scope is parallel y-target layouts at nominal depth 100 mm. Evaluation is performed on target-pair transverse profiles, not pooled as independent simulations. Finite baseline samples and target geometry fix the row population for every method. Association half-width is radius+4 mm; each side requires at least three transverse samples and the intervening core at least three samples. Pair clipping, finite-support coverage below 90%, or along span below 50 mm excludes the pair by geometry/support, before method-specific peak detection.

Peak prominence must be at least 20% of its amplitude and amplitude at least 5% of a common baseline target-reference scale. Both target-associated peaks and a valley at least 20% below the weaker peak define a resolved profile. Missing peaks remain in the denominator as failures. Peak locations may be redetected in each method, but the evaluated rows do not change.

S16,S21,S62,S63,S64,S65,S75,S76 have defined layout fractions. S22/S23 and the four orthogonal layouts are outside the current evaluator's implemented depth/orientation scope, not physically impossible to evaluate. S61 has only two intervening core samples (and an edge-clipped pair), below the fixed three-sample rule. It is not excluded because TPRS failed to find peaks. Counts and exclusions are retained in the full research archive, outside this package. Means use defined layout fractions; these cases must not be silently represented as all 15 layouts or zero-filled.

## 11. Laboratory detection and threshold check

The supplied nominal count, depth and spacing are four, 100 mm and 100 mm. A baseline-image translation defines the evaluation coordinates; it is not independent surveyed XY and is not used by support inference or the detector. The archived detector analysis used frozen, 6 mm voxel arrays with a shared original log1p min/max scale. Depth domain is 25–250 mm, x-domain −0.55 to −0.05 m.

For evaluation, keep y-oriented detections of length≥150 mm within target extent±50 mm and depth 100±20 mm. Hungarian assignment in the transverse/depth plane uses 15 mm tolerance. Detector parameters: residual threshold 15 mm, max_trials=200, min_inliers=30, min_inlier_ratio=0.03, weight_power=3, merge_distance=20 mm, max_rebars=20. The source RANSAC uses deterministic seed 1. Only the intensity threshold varies on 0.05–0.95 at 0.05 steps, fixed before the sweep.

At 0.5, the original 4TP/5FP versus 4TP/1FP result is reproduced. Baseline reaches 4TP/0FP at 0.65; TPRS reaches it at 0.40 (also at other tested thresholds). These are evaluated grid points, not continuous global optima. Therefore the data do not establish higher best attainable detection accuracy for TPRS on this specimen. Per-threshold TP/FP labels and assignment errors remain in the full research archive. This package does not contain 3D-RC or its inputs; this paragraph documents the supplementary analysis only.

Target amplitude bands in Fig.4 are at 100 mm; current residual bands are at 102 mm. The latter is a baseline-selected lower-bound maximum, not a verified deep hyperbola-crossing vertex.

## 12. Minimal example and provenance

`examples/scan.npz` is one existing synthetic scan (internal identifier S65). `examples/reference_library.npz` contains the six independent calibration responses. The example supplies no scene target coordinates to support estimation. It uses single-scan adaptation; the study used pooled observations from each acquisition.

The three implementation modules retain the validated research algorithm: `reference.py` loads/interpolates references and builds weights; `support.py` adapts/fits templates and screens anchors; `core.py` performs conditional multi-layer search. `__init__.py` exposes the public classes. The full evaluation archive remains outside this release folder.

GPR2PCD checkout HEAD observed during preparation: `0b556dd087d71659ec334729803a444875dc7aa9`. A commit identifier alone does not certify an unmodified working tree. This package does not reproduce the complete acquisition-to-C-scan pipeline.

## 13. Default settings

The executable defaults are in `tprs/support.py` and `tprs/core.py`. The values used in this example are listed below for convenience. Units are metres and nanoseconds unless specified.

```json
{
  "velocity_m_ns": 0.113,
  "fit_dt_ns": 0.027,
  "time_end_ns": 3.5,
  "spatial_step_m": 0.008,
  "edge_margin_m": 0.0,
  "candidate_depths_m": [
    0.05,
    0.15,
    0.01
  ],
  "fit_depth_m": [
    0.025,
    0.168
  ],
  "reference_depth_m": [
    0.025,
    0.175
  ],
  "time_stride": 4,
  "maximum_atoms": 12,
  "minimum_gain": 0.01,
  "lateral_exclusion_m": 0.02,
  "threshold_fraction": 0.5,
  "depth_rule": "sequential_conditional_layers",
  "spectral_floor": 0.001,
  "spectral_clip": [
    0.25,
    4.0
  ],
  "spectral_smooth_bins": 10,
  "folds": 4,
  "protection": {
    "lateral_inner_halfwidth_m": 0.016,
    "lateral_outer_halfwidth_m": 0.024,
    "depth_inner_halfwidth_m": 0.02,
    "depth_outer_halfwidth_m": 0.028,
    "attenuation_alpha": 0.5,
    "application_depth_m": [
      0.025,
      0.18
    ]
  },
  "maximum_layers": 4,
  "minimum_layer_separation_m": 0.03,
  "minimum_conditional_gain": 0.02,
  "continuation_null_multiplier": 1.25,
  "shallow_depth_uncertainty_m": 0.01,
  "shallow_lateral_uncertainty_m": 0.008,
  "conditional_coverage_fraction": 0.5
}
```
