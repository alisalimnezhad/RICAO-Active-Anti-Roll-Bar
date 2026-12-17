from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)

BANKS = (("pm5", 9, 2026092705), ("pm10", 10, 2026092710))
BLOCKS = {
    "operating_coordinates": list(range(0, 3)),
    "plant_perturbations": list(range(3, 18)),
    "feedback_perturbations": list(range(18, 38)),
    "fir_perturbations": list(range(38, 50)),
}


def projection_metrics(points: np.ndarray) -> tuple[dict, list[dict]]:
    centered = points - points.mean(axis=0)
    correlation = np.corrcoef(points, rowvar=False)
    upper = correlation[np.triu_indices(points.shape[1], k=1)]
    singular_values = np.linalg.svd(centered, compute_uv=False)
    tolerance = max(centered.shape) * np.finfo(float).eps * singular_values[0]
    rank = int(np.count_nonzero(singular_values > tolerance))
    pair_rows = []
    occupancies = []
    for first, second in itertools.combinations(range(points.shape[1]), 2):
        bins = np.zeros((4, 4), dtype=int)
        indices = np.minimum((points[:, [first, second]] * 4).astype(int), 3)
        np.add.at(bins, (indices[:, 0], indices[:, 1]), 1)
        occupied = int(np.count_nonzero(bins))
        occupancies.append(occupied / 16.0)
        pair_rows.append({
            "coordinate_i": first,
            "coordinate_j": second,
            "pearson_correlation": float(correlation[first, second]),
            "occupied_cells_4x4": occupied,
            "empty_cells_4x4": 16 - occupied,
        })
    metrics = {
        "sample_count": int(points.shape[0]),
        "dimension": int(points.shape[1]),
        "centered_sample_matrix_rank": rank,
        "max_absolute_pairwise_correlation": float(np.max(np.abs(upper))),
        "mean_absolute_pairwise_correlation": float(np.mean(np.abs(upper))),
        "min_absolute_pairwise_correlation": float(np.min(np.abs(upper))),
        "mean_4x4_pair_projection_occupancy": float(np.mean(occupancies)),
        "min_4x4_pair_projection_occupancy": float(np.min(occupancies)),
        "max_4x4_pair_projection_occupancy": float(np.max(occupancies)),
        "all_coordinates_vary": bool(np.all(np.ptp(points, axis=0) > 0.0)),
        "all_samples_in_unit_cube": bool(np.all((points >= 0.0) & (points < 1.0))),
    }
    return metrics, pair_rows


def main() -> None:
    result = {
        "purpose": "Projection diagnostics for the predeclared 50-coordinate Sobol stress design.",
        "dimension": 50,
        "coordinate_blocks": BLOCKS,
        "blocks_are_disjoint": len(set(sum(BLOCKS.values(), []))) == 50,
        "effective_dimension_definition": "50 distinct Sobol coordinates are consumed by the declared map; this is not an effective-dimension estimate of the plant response.",
        "symmetric_plant_controller_audit": "not performed by this projection-only script",
        "banks": {},
    }
    pair_rows = []
    for name, power, seed in BANKS:
        sampler = qmc.Sobol(d=50, scramble=True, seed=seed)
        points = sampler.random_base2(power)
        metrics, rows = projection_metrics(points)
        result["banks"][name] = {"power": power, "seed": seed, **metrics}
        pair_rows.extend({"bank": name, **row} for row in rows)
    (OUTPUTS / "sobol_projection_audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    with (OUTPUTS / "sobol_projection_pairs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pair_rows[0]))
        writer.writeheader()
        writer.writerows(pair_rows)


if __name__ == "__main__":
    main()