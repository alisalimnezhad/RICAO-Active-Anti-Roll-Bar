from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
OUTPUTS = ROOT / "outputs"
TABLES = ROOT / "tables"
CSV_DIR = TABLES / "csv"
OUTPUTS.mkdir(parents=True, exist_ok=True)
CSV_DIR.mkdir(parents=True, exist_ok=True)


def load_v4():
    module_path = WORKSPACE / "certified_aarb_v4" / "study.py"
    spec = importlib.util.spec_from_file_location("revision_v4_study", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    v4 = load_v4()
    archive_path = WORKSPACE / "certified_aarb_v5_rear_audit" / "outputs" / "error_budget" / "error_budget.json"
    archive = json.loads(archive_path.read_text())
    point = archive["limiting_point"]
    gain = v4.ParametricStudy(speed_kmh=70.0).K.copy()
    study = v4.study_at(
        point["speed_kmh"], point["mass_fraction"], point["payload_height"],
        gain, phases=9, label="archived limiting rear-margin plant",
    )
    coefficient_path = WORKSPACE / "certified_aarb_v4" / "outputs" / "fixed_rear_protected_coefficients.csv"
    coefficients = np.loadtxt(coefficient_path, delimiter=",").reshape(2, 6)
    phases = 81
    phase_times = np.linspace(0.0, study.h, phases)
    spacing = float(study.h / (phases - 1))
    correction, second, vbar = study._intersample_correction(coefficients.reshape(-1), spacing)

    scale = np.asarray(v4.base.STATE_SCALE, dtype=float)
    sinv = np.diag(1.0 / scale)
    s = np.diag(scale)
    j_matrix = np.zeros((14, 14))
    j_matrix[:10, :10] = sinv @ study.A @ s
    j_matrix[:10, 10:12] = sinv @ study.B * v4.base.I0
    j_matrix[:10, 12] = sinv @ study.D[:, 0]
    j_matrix[12, 13] = 1.0
    c_augmented = np.zeros((16, 14))
    c_augmented[:, :10] = study.C @ s
    c_augmented[:, 10:12] = study.Du * v4.base.I0
    c_augmented[:, 12] = study.Ddelta
    second_direct = np.abs(c_augmented @ (j_matrix @ j_matrix)) @ (
        __import__("scipy").linalg.expm(np.abs(j_matrix) * study.h) @ vbar
    )
    if not np.allclose(second, second_direct, rtol=2e-12, atol=1e-14):
        raise AssertionError("independent intersample formula reconstruction differs")
    names = list(study.names)
    rows = []
    for index, name in enumerate(names):
        rows.append({
            "output": name,
            "M_y_per_s2_normalized": float(second[index]),
            "81_phase_remainder": float(correction[index]),
            "controller_interval_s": float(study.h),
            "phase_spacing_s": spacing,
        })
    result = {
        "status": "PASS",
        "scope": "reconstruction of the archived linear-model componentwise intersample remainder; binary64 numerical evidence, not interval verification",
        "source_inputs": [
            str(archive_path.relative_to(WORKSPACE)),
            str(coefficient_path.relative_to(WORKSPACE)),
        ],
        "limiting_plant": point,
        "phases": phases,
        "phase_grid_start_s": float(phase_times[0]),
        "phase_grid_end_s": float(phase_times[-1]),
        "phase_grid_includes_both_endpoints": bool(phase_times[0] == 0.0 and phase_times[-1] == study.h),
        "hold_interval_s": float(study.h),
        "phase_spacing_s": spacing,
        "hold_intervals_per_4s_horizon": int(round(4.0 / study.h)),
        "induced_matrix_norm": "infinity norm, max_i sum_j |J_ij|",
        "induced_infinity_norm_J_per_s": float(np.linalg.norm(j_matrix, ord=np.inf)),
        "augmented_state_order": [
            "10 scaled plant states", "2 normalized held currents", "road-wheel angle", "road-wheel steering rate"
        ],
        "interval_start_componentwise_support_bound_vbar": [float(value) for value in vbar],
        "uniform_start_bound_method": "componentwise support LPs over the full steering polytope; time invariance and zero-knot padding map any earlier admissible interval-start history into the terminal interval support problem",
        "per_output": rows,
        "formula": "M_y = |C_a J^2| exp(|J| h) vbar; chord remainder = M_y * phase_spacing^2 / 8, applied separately within each hold interval",
        "independent_formula_reconstruction_max_abs_difference": float(np.max(np.abs(second - second_direct))),
    }
    (OUTPUTS / "intersample_remainder_audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    for path in (TABLES / "intersample_remainder.csv", CSV_DIR / "intersample_remainder.csv"):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (TABLES / "intersample_remainder.tex").open("w") as stream:
        stream.write("\\begin{tabular}{lrr}\n\\toprule\nOutput & $M_y$ & Remainder \\\\\n")
        stream.write(" & (normalized s$^{-2}$) & (normalized) \\\\\n\\midrule\n")
        for row in rows:
            stream.write(
                f"{row['output'].replace('_', r'\_')} & "
                f"{row['M_y_per_s2_normalized']:.8e} & "
                f"{row['81_phase_remainder']:.8e} \\\\\n"
            )
        stream.write("\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main()