<div align="center">

# TPRS
### Target-Protected Residual Suppression

**Keep the targets. Suppress the residual. See the structure.**

<code>Python 3.10+</code> · <code>NumPy + SciPy</code> · <code>Runnable example included</code>

[See the results](#see-the-difference) · [Quick start](#quick-start) · [Your own data](#use-your-own-data) · [Method details](docs/appendix.md)

</div>

TPRS makes nearby targets easier to distinguish in ground-penetrating radar (GPR) images. It suppresses inter-target residual responses while protecting regions supported by the measured waveforms.

The method estimates approximate target support from **signed B-scans**, then applies soft weights to the **migrated Hilbert envelope** before C-scan generation. Target support is estimated directly from the radar data and an independent single-target reference library.

## See the difference

<p align="center">
  <img src="assets/bscan_envelope_before_after.png" alt="Migrated B-scan envelopes before and after TPRS, on the same amplitude scale." width="100%">
</p>

**A change you can reproduce.** Dense parallel targets at 100 mm depth, with 70 mm spacing. The two panels use the same linear amplitude scale. Run the bundled example to generate these before-and-after arrays.

### From B-scans to C-scans

<p align="center">
  <img src="assets/cscan_target_and_residual.png" alt="Before-and-after C-scans at the 100 mm target layer and a 116 mm residual slice." width="90%">
</p>

**Clearer target patterns, weaker inter-target ridges.** This simulated layout has 60 mm target spacing. The upper row shows the target layer; the lower row shows a deeper residual slice. All four panels share the same color scale and imaging settings.

### Evaluated across simulated layouts

<p align="center">
  <img src="assets/benchmark_residual_retention.png" alt="Residual retention across 15 simulated layouts, comparing CF1D, CF2D, SVD and TPRS." width="90%">
</p>

**95.66% mean target retention · 62.56% mean residual retention.** CF and SVD baselines are evaluated in the same imaging pipeline, with their strengths matched to TPRS target retention in each layout. Bars show layout means; dots show individual results. Evaluation definitions are in the [appendix](docs/appendix.md).

## How it works

```text
Signed B-scan + single-target references
                    │
          Adapt the reference waveforms
                    │
          Estimate support, shallow → deep
                    │
          Build soft protection windows
                    │
Migrated envelope ──┴──→ Weighted envelope ──→ C-scans / voxels / point clouds
```

1. **Adapt.** Match the reference waveforms to the acquisition's spectral characteristics and accommodate phase differences.
2. **Locate support.** Search from shallow to deep, accounting for fitted shallower responses when evaluating deeper candidates.
3. **Protect and attenuate.** Place tapered windows around accepted support and apply bounded weights to the original migrated envelope.

The resulting continuous-amplitude representation supports visual interpretation and downstream target detection, voxel analysis, and point-cloud reconstruction.

## Quick start

Use **Python 3.10 or newer**. From this folder, run:

```sh
python -m pip install numpy scipy
python examples/run_example.py
```

Everything needed for the example is included: one synthetic signed B-scan, its migrated envelope, and six independent single-target reference responses.

The script prints the accepted layer depths and number of protection centres, then saves **`examples/output.npz`**. For the included scan, the accepted depth is **0.100 m**, with **six protection centres**.

```python
import numpy as np

with np.load("examples/output.npz") as result:
    before = result["before"]
    after = result["after"]
    print(before.shape, after.shape)
```

<details>
<summary><b>What is saved in the output?</b></summary>

- **`before`, `after`** — envelope amplitudes before and after TPRS.
- **`protection`** — estimated protection strength, from 0 to 1.
- **`weight`** — multiplier applied to each envelope sample.
- **`lateral_m`, `depth_m`** — coordinates in metres.

The protection centres describe approximate target-associated support. Downstream detection algorithms can use the weighted images to estimate individual objects and their geometry.

</details>

## Use your own data

Start with [examples/run_example.py](examples/run_example.py) and provide:

- A time-zero-corrected **signed B-scan**, shaped `(traces, time samples)`.
- Ascending **lateral coordinates** in metres and a **time interval** in nanoseconds.
- Its nonnegative **migrated Hilbert envelope**, shaped `(traces, depth samples)`.
- The corresponding **depth coordinates** in metres.

Keep the signed B-scan and envelope on the same lateral grid. Prepare the migrated envelope with your imaging pipeline; TPRS resamples the signed observations, removes the trace mean, estimates support, and applies the weights.

For several scans from one acquisition, construct their observations first and call `model.adapt(observations)` once, followed by `model.calibrate()`. Then estimate support for each scan and apply its weights once to the original envelope.

The example uses one scan for adaptation. For a new antenna or material, select matching reference responses and set the propagation velocity, search depths, and protection-window widths. Keep the amplitude scale consistent before and after weighting.

## Explore the implementation

```text
TPRS/
├── README.md
├── assets/                   # Figures, source data and plotting scripts
├── docs/
│   └── appendix.md           # Method and evaluation details
├── tprs/
│   ├── __init__.py           # Public classes and defaults
│   ├── reference.py          # Reference library and protection weights
│   ├── support.py            # Waveform adaptation and template fitting
│   └── core.py               # Sequential layer search
└── examples/
    ├── run_example.py        # Complete support-estimation and weighting example
    ├── scan.npz              # Signed scan, migrated envelope and coordinates
    └── reference_library.npz # Six independent reference responses
```
The [technical appendix](docs/appendix.md) covers template adaptation, fitting, calibration, deeper-layer acceptance, protection weights, and evaluation definitions.
