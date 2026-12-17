from __future__ import annotations

import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
SOURCE = WORKSPACE / "certified_aarb_v5_rear_audit" / "outputs" / "error_budget" / "error_budget.json"
OUTPUTS = ROOT / "outputs"
TABLES = ROOT / "tables"
CSV_DIR = TABLES / "csv"
OUTPUTS.mkdir(parents=True, exist_ok=True)
CSV_DIR.mkdir(parents=True, exist_ok=True)


def exact_dot(first: np.ndarray, second: np.ndarray) -> Fraction:
    return sum(
        (Fraction.from_float(float(a)) * Fraction.from_float(float(b))
         for a, b in zip(first, second)),
        Fraction(0, 1),
    )


def violations(witness: np.ndarray, rate_step: float) -> tuple[float, float]:
    box = max(float(np.max(witness - 1.0)), float(np.max(-1.0 - witness)), 0.0)
    rate = max(float(np.max(np.abs(np.diff(witness)) - rate_step)), 0.0)
    return box, rate


def repair(witness: np.ndarray, rate_step: float) -> tuple[np.ndarray, float]:
    repaired = np.clip(witness, -1.0, 1.0)
    step = float(np.max(np.abs(np.diff(repaired))))
    scale = min(1.0, rate_step / step) if step else 1.0
    scale *= 1.0 - 128.0 * np.finfo(float).eps
    repaired = np.clip(witness, -1.0, 1.0) * scale
    for _ in range(8):
        box_violation, rate_violation = violations(repaired, rate_step)
        if box_violation == 0.0 and rate_violation == 0.0:
            return repaired, scale
        scale *= 1.0 - 128.0 * np.finfo(float).eps
        repaired = np.clip(witness, -1.0, 1.0) * scale
    raise RuntimeError("feasibility repair did not reach the declared polytope")


def main() -> None:
    archive = json.loads(SOURCE.read_text())
    baseline = archive["meshes"]["81"]["baseline"]
    witness = np.asarray(baseline["primal_active_witness"], dtype=float)
    objective = np.asarray(baseline["primal_active_vector"], dtype=float)
    rate_step = float(np.deg2rad(5.0) * 0.02 / np.deg2rad(2.0))
    raw_box, raw_rate = violations(witness, rate_step)
    repaired, scale = repair(witness, rate_step)
    repaired_box, repaired_rate = violations(repaired, rate_step)
    raw_exact = exact_dot(objective, witness)
    repaired_exact = exact_dot(objective, repaired)
    raw_value = float(raw_exact)
    repaired_value = float(repaired_exact)
    row = {
        "source_case": "archived 81-phase limiting rear baseline feasible witness",
        "speed_kmh": archive["limiting_point"]["speed_kmh"],
        "payload_mass_fraction": archive["limiting_point"]["mass_fraction"],
        "payload_height_m": archive["limiting_point"]["payload_height"],
        "phase_time_s": baseline["primal_active_phase_time_s"],
        "sample_count": len(witness),
        "rate_step_limit": rate_step,
        "raw_max_box_violation": raw_box,
        "raw_max_rate_violation": raw_rate,
        "repair_scale": scale,
        "repaired_max_box_violation": repaired_box,
        "repaired_max_rate_violation": repaired_rate,
        "raw_objective_binary64": raw_value,
        "repaired_objective_binary64": repaired_value,
        "objective_reduction": raw_value - repaired_value,
        "raw_objective_exact_fraction": f"{raw_exact.numerator}/{raw_exact.denominator}",
        "repaired_objective_exact_fraction": f"{repaired_exact.numerator}/{repaired_exact.denominator}",
        "archived_feasible_lower": baseline["grid_feasible_lower"],
        "archived_reconstruction_difference": raw_value - baseline["grid_feasible_lower"],
        "scope": "witness feasibility and objective only; not a complete interval-arithmetic upper/lower-bound audit",
    }
    result = {
        "status": "PASS" if repaired_box == 0.0 and repaired_rate == 0.0 else "FAIL",
        "input_artifact": str(SOURCE.relative_to(WORKSPACE)),
        "repair_method": "clip to the amplitude box, then uniformly contract toward zero until all FOH adjacent-rate constraints pass in binary64",
        "polytope": "|w_k| <= 1 and |w_k-w_{k-1}| <= 0.05 for all adjacent knots",
        "row": row,
    }
    (OUTPUTS / "witness_repair_audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    target = TABLES / "Table_19_Limiting_rear_witness_repair.csv"
    for path in (target, CSV_DIR / target.name):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()