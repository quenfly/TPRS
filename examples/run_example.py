"""Minimal TPRS example: signed B-scan -> support -> envelope weighting."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tprs import MultilayerProtector, ReferenceLibrary


def main():
    folder = Path(__file__).resolve().parent
    library = ReferenceLibrary.load(folder / "reference_library.npz")
    model = MultilayerProtector(library)  # Defaults are defined in tprs/.

    with np.load(folder / "scan.npz", allow_pickle=False) as scan:
        observation = model.observation(
            scan["signed"], scan["lateral_m"], float(scan["dt_ns"])
        )
        model.adapt([observation])
        model.calibrate()
        support = model.estimate(observation)
        protection, weight = model.weights(
            support["estimates"], scan["lateral_m"], scan["depth_m"]
        )
        np.savez_compressed(
            folder / "output.npz",
            before=scan["envelope"],
            after=scan["envelope"] * weight,
            protection=protection,
            weight=weight,
            lateral_m=scan["lateral_m"],
            depth_m=scan["depth_m"],
        )
    print("Accepted depths (m):", support["accepted_depths_m"])
    print("Protection centres:", len(support["estimates"]))
    print("Saved:", folder / "output.npz")


if __name__ == "__main__":
    main()
