# TPRS: Target-Protected Residual Suppression

TPRS reduces unwanted responses between nearby targets in GPR images while protecting estimated target regions.

It uses a signed B-scan to estimate where target responses may be present. It then applies soft weights to the corresponding **migrated Hilbert envelope**, before C-scan generation. It does not require the target locations or a detector as inputs.

## Run the example

Use Python 3.10 or newer. From this folder, run:

```sh
python -m pip install numpy scipy
python examples/run_example.py
```

The example includes one synthetic B-scan, its migrated envelope, and a small independent single-target reference library. No other project or data download is needed.

The script writes `examples/output.npz` containing:

- `before` and `after`: envelope amplitudes before and after TPRS;
- `protection`: the estimated protection field, from 0 to 1;
- `weight`: the multiplier applied to each envelope sample;
- `lateral_m` and `depth_m`: coordinates in metres.

It also prints the accepted layer depths and number of protection centres. These are approximate supports, not final object detections.

To inspect the arrays:

```python
import numpy as np
result = np.load("examples/output.npz")
print(result["before"].shape, result["after"].shape)
```

## What does each file do?

```text
TPRS_minimal/
├── README.md
├── docs/
│   └── appendix.md
├── tprs/
│   ├── __init__.py
│   ├── reference.py
│   ├── support.py
│   └── core.py
└── examples/
    ├── run_example.py
    ├── scan.npz
    └── reference_library.npz
```

- **`README.md`**: start here for installation, the example command, and input/output descriptions.
- **`docs/appendix.md`**: supplementary details omitted from the paper, including template adaptation, fitting, calibration, layer acceptance, protection weights, and evaluation definitions.
- **`tprs/__init__.py`**: makes the main classes and default settings available through `from tprs import ...`.
- **`tprs/reference.py`**: loads and interpolates the single-target reference responses and constructs the tapered protection windows and attenuation weights.
- **`tprs/support.py`**: adapts reference waveforms to the acquisition, fits candidate templates, and checks their predictive and phase consistency.
- **`tprs/core.py`**: searches supported layers from shallow to deep while accounting for shallower responses. This is the main multi-layer TPRS implementation.
- **`examples/run_example.py`**: runs the complete TPRS support-estimation and weighting steps on the included scan. Start with this file when adapting the method to your own data.
- **`examples/scan.npz`**: contains one synthetic signed B-scan, its migrated envelope, lateral and depth coordinates, and the time-sampling interval.
- **`examples/reference_library.npz`**: contains the six independent single-target responses used to adapt and calibrate the example.

Running the example creates **`examples/output.npz`**, which stores the before/after envelopes, protection field, weights, and coordinates. This generated file is not part of the initial download.

## Use your own data

Follow `examples/run_example.py`. Provide:

- a time-zero-corrected signed B-scan with shape `(number of traces, number of time samples)`;
- an ascending lateral coordinate for each trace, in metres, and the time interval in nanoseconds;
- its nonnegative migrated Hilbert envelope with shape `(number of traces, number of depth samples)`;
- the corresponding depth coordinates, in metres.

Keep the B-scan and envelope on the same lateral grid. The observation step resamples the signed data and removes the trace mean. It does not perform migration.

For several scans from one acquisition, build their observations first and call `model.adapt(observations)` once, followed by `model.calibrate()`. Then estimate support for each scan and apply its weights once to the original envelope. The small example uses only one scan for adaptation.

The included defaults are the study settings, not universal settings for every antenna or material. For other conditions, use suitable reference responses and check the velocity, depth range and window sizes. Preserve the same amplitude scale before and after weighting.

## Scope

This is a small method demo, not the complete GPR2PCD imaging pipeline or a script to reproduce every paper figure. The appendix explains the method and evaluation rules. Full research records remain in the author's project archive.

A distribution license has not yet been selected. No repository URL or license is assumed in this local draft.
