from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class ReferenceNode:
    family: str
    nominal_depth_m: float
    center_m: float
    lateral_m: np.ndarray
    time_ns: np.ndarray
    signed_response: np.ndarray

class ReferenceLibrary:
    def __init__(self, nodes: list[ReferenceNode]):
        if not nodes:
            raise ValueError("reference library is empty")
        self.nodes = nodes

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceLibrary":
        with np.load(path, allow_pickle=False) as data:
            count = int(data["count"])
            nodes = []
            for i in range(count):
                nodes.append(ReferenceNode(
                    family=str(data[f"family_{i}"].item()),
                    nominal_depth_m=float(data[f"depth_{i}"]),
                    center_m=float(data[f"center_{i}"]),
                    lateral_m=np.asarray(data[f"x_{i}"], dtype=float),
                    time_ns=np.asarray(data[f"time_{i}"], dtype=float),
                    signed_response=np.asarray(data[f"response_{i}"], dtype=float),
                ))
        return cls(nodes)

    @property
    def families(self) -> dict[str, list[ReferenceNode]]:
        out: dict[str, list[ReferenceNode]] = {}
        for node in self.nodes:
            out.setdefault(node.family, []).append(node)
        for nodes in out.values():
            nodes.sort(key=lambda n: n.nominal_depth_m)
        return out

def _cosine_taper(distance: np.ndarray, inner: float, outer: float) -> np.ndarray:
    if not 0 <= inner < outer:
        raise ValueError("window half-widths must satisfy 0 <= inner < outer")
    phase = np.clip((np.abs(distance) - inner) / (outer - inner), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * phase))

class TargetProtectedWeighter:
    def __init__(self, config, library=None):
        self.config=config
        self.library=library

    def protection_field(self, estimates: list[dict[str, float | str]], lateral_m: np.ndarray,
                         depth_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_cfg = self.config["protection"]
        lateral = np.asarray(lateral_m, dtype=float)
        depth = np.asarray(depth_m, dtype=float)
        protection = np.zeros((lateral.size, depth.size), dtype=float)
        for estimate in estimates:
            lateral_taper = _cosine_taper(
                lateral[:, None] - float(estimate["position_m"]),
                float(p_cfg["lateral_inner_halfwidth_m"]),
                float(p_cfg["lateral_outer_halfwidth_m"]),
            )
            depth_taper = _cosine_taper(
                depth[None, :] - float(estimate["depth_m"]),
                float(p_cfg["depth_inner_halfwidth_m"]),
                float(p_cfg["depth_outer_halfwidth_m"]),
            )
            protection = np.maximum(protection, lateral_taper * depth_taper)
        alpha = float(p_cfg["attenuation_alpha"])
        weight = 1.0 - alpha * (1.0 - protection)
        if not estimates:
            weight[:] = 1.0
        lo, hi = map(float, p_cfg["application_depth_m"])
        weight[:, (depth < lo) | (depth > hi)] = 1.0
        return protection, weight
