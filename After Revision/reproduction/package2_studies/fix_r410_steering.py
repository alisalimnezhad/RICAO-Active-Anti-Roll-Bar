from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_5"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
AFTER = HERE.parents[1]
OUT = AFTER / "outputs" / "package2"
STUDY_PATH = HERE / "steering_init_horizon_fir.py"
SPEC = importlib.util.spec_from_file_location("r410_steering_study", STUDY_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load study helpers from {STUDY_PATH}")
STUDY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STUDY
SPEC.loader.exec_module(STUDY)


def rate_sign_transitions(steering_knots_deg):
    rates = np.diff(np.asarray(steering_knots_deg, dtype=float))
    rates = rates[np.abs(rates) > 1e-9]
    return int(np.count_nonzero(np.diff(np.sign(rates))))


def main():
    started = time.perf_counter()
    overrides = STUDY.S2A.V14.distributed_payload_overrides(0.05, 1.475)
    with STUDY.steering_configuration(1.0, 5.0, STUDY.DEFAULT_TAPS):
        plant = STUDY.make_study(75.0, overrides, phases=9, label="R4.10 limiting plant")
        baseline = plant.evaluate(np.zeros(12), phases=81)
        checks = {}
        for key, coefficient_scale in (("fixed_physical_fir_gain", 0.5), ("fixed_normalized_coefficients", 1.0)):
            coefficients = STUDY.FIR_RESERVE_5 * coefficient_scale
            evaluation = plant.evaluate(coefficients.reshape(-1), phases=81)
            result = STUDY.witness_summary(plant, evaluation, coefficients, baseline, 1.0, 5.0)
            result["coefficient_scale_from_2deg_design"] = coefficient_scale
            result["physical_gain_ratio_to_2deg_design"] = coefficient_scale * 2.0
            result["witness_rate_sign_transitions"] = rate_sign_transitions(result["witness_road_wheel_knots_deg"])
            checks[key] = result

    archived = json.loads((OUT / "narrow_amplitude_witnesses.json").read_text(encoding="utf-8"))
    reference = next(row for row in archived["rows"] if float(row["amplitude_deg"]) == 2.0)
    reference_rate_count = rate_sign_transitions(reference["witness_road_wheel_knots_deg"])
    reference_result = {
        "U_rear": float(reference["U_rear"]),
        "witness_rate_sign_transitions": reference_rate_count,
    }
    difference = checks["fixed_physical_fir_gain"]["U_rear"] - reference_result["U_rear"]
    result = {
        "protocol": "81-phase support check at 75 km/h and 5% payload (1.475 m)",
        "steering_family": {"amplitude_deg": 1.0, "rate_limit_deg_s": 5.0, "eta": 0.1},
        "physical_subset_argument": "The 1-degree/5-degrees-per-second physical steering set is contained in the 2-degree/5-degrees-per-second set. Scaling normalized FIR taps by 0.5 preserves physical gain because f/delta_max is unchanged.",
        "fixed_physical_minus_2deg_rear_bound": difference,
        "subset_bound_check_passed": bool(difference <= 0.0),
        "fixed_physical_fir_gain": checks["fixed_physical_fir_gain"],
        "fixed_normalized_coefficients": checks["fixed_normalized_coefficients"],
        "archived_2deg_fixed_gain_reference": reference_result,
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "r410_fixed_gain_check.json").write_text(
        json.dumps(STUDY.json_safe(result), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "elapsed_seconds": result["elapsed_seconds"],
        "fixed_physical_U_rear": result["fixed_physical_fir_gain"]["U_rear"],
        "fixed_physical_margin_percent": result["fixed_physical_fir_gain"]["one_sided_rear_margin_percent"],
        "fixed_normalized_U_rear": result["fixed_normalized_coefficients"]["U_rear"],
        "fixed_normalized_margin_percent": result["fixed_normalized_coefficients"]["one_sided_rear_margin_percent"],
        "rate_sign_transitions": [
            result["fixed_physical_fir_gain"]["witness_rate_sign_transitions"],
            result["fixed_normalized_coefficients"]["witness_rate_sign_transitions"],
            reference_result["witness_rate_sign_transitions"],
        ],
        "subset_bound_check_passed": result["subset_bound_check_passed"],
    }, indent=2))


if __name__ == "__main__":
    main()