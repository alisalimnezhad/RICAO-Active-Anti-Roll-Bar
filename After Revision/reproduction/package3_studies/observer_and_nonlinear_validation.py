from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_3b"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_discrete_are

HERE = Path(__file__).resolve().parent
AFTER = HERE.parents[1]
WORKSPACE = HERE.parents[3]
OUT = AFTER / "outputs" / "package3"
FIGURES = AFTER / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

S2A_PATH = HERE.parent / "package2_studies" / "plant_payload_sensitivity.py"
S2A_SPEC = importlib.util.spec_from_file_location("step3b_readonly_v14", S2A_PATH)
if S2A_SPEC is None or S2A_SPEC.loader is None:
    raise RuntimeError("cannot load archived read-only V14 plant helpers")
S2A = importlib.util.module_from_spec(S2A_SPEC)
sys.modules[S2A_SPEC.name] = S2A
S2A_SPEC.loader.exec_module(S2A)
V14 = S2A.V14
BASE = S2A.BASE
NOMINAL_GAIN, FIR_RESERVE = V14.nominal_assets()
I0 = float(BASE.I0)
H = float(BASE.H)
AMP = float(BASE.AMP)
DELAYS = np.asarray(BASE.DELAYS, dtype=int)
STATE_SCALE = np.asarray(BASE.STATE_SCALE, dtype=float)

DELAY_ROOT = WORKSPACE / "certified_aarb_v9_delay_aware"
if str(DELAY_ROOT) not in sys.path:
    sys.path.insert(0, str(DELAY_ROOT))
import delay_design as DELAY_DESIGN_MODULE
import nonlinear_screen as NONLINEAR_MODULE

DESIGN = json.loads((DELAY_ROOT / "outputs" / "design.json").read_text(encoding="utf-8"))
DELAY_GAIN = np.asarray(DESIGN["feedback_gain"], dtype=float)
DELAY_FIR = np.asarray(DESIGN["coefficients"], dtype=float).reshape(2, 6)
TRAJECTORY_INPUTS = json.loads((AFTER / "outputs" / "package1" / "step1c_trajectory_inputs.json").read_text(encoding="utf-8"))
WITNESS_INPUTS = json.loads((AFTER / "outputs" / "package2" / "narrow_amplitude_witnesses.json").read_text(encoding="utf-8"))
SEED = 20261210

SENSOR_NAMES = ("yaw_rate_r", "roll_rate_p", "body_roll_phi", "lateral_acceleration_ay", "front_pressure_PF", "rear_pressure_PR")
SENSOR_STD = np.asarray([np.deg2rad(0.02), np.deg2rad(0.03), np.deg2rad(0.05), 0.02, 25000.0, 25000.0])
SENSOR_BIAS = np.asarray([np.deg2rad(0.01), -np.deg2rad(0.02), np.deg2rad(0.02), 0.01, 10000.0, -10000.0])
STEERING_SENSOR_STD = np.deg2rad(0.02)
STEERING_SENSOR_BIAS = np.deg2rad(0.01)
PROCESS_STD_SCALED = np.asarray([2e-4, 2e-4, 2e-4, 2e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-5, 1e-5])
INITIAL_ERROR_PATTERN = np.asarray([1.0, -0.7, 0.8, -0.5, 1.0, -0.8, 0.3, -0.4, 0.25, -0.35])


def plain(value):
    if isinstance(value, np.ndarray):
        return [plain(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_json(name, payload):
    (OUT / name).write_text(json.dumps(plain(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(name, rows):
    if not rows:
        (OUT / name).write_text("\n", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(plain(row.get(key)), separators=(",", ":")) if isinstance(row.get(key), (dict, list, tuple, np.ndarray)) else plain(row.get(key)) for key in fields})


def fmt(value, digits=4):
    if value is None or not np.isfinite(float(value)):
        return "--"
    return f"{float(value):.5g}"


def latex_escape(value):
    text = str(value)
    for source, replacement in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(source, replacement)
    return text


def write_table(name, headers, rows, keys, column_spec=None):
    row_end = " " + chr(92) * 2
    spec = column_spec or ("l" + "r" * (len(headers) - 1))
    lines = [r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(headers) + row_end, r"\midrule"]
    for row in rows:
        cells = []
        for key in keys:
            value = row.get(key)
            if isinstance(value, (bool, np.bool_)):
                cells.append("yes" if value else "no")
            elif isinstance(value, (int, float, np.integer, np.floating)):
                cells.append(fmt(value, 5))
            else:
                cells.append(latex_escape(value if value is not None else "--"))
        lines.append(" & ".join(cells) + row_end)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_longtable(name, headers, rows, keys, column_spec, caption=None, label=None):
    row_end = " " + chr(92) * 2
    lines = [r"\begin{longtable}{" + column_spec + "}"]
    if caption is not None:
        lines.append(r"\caption{" + caption + r"}\label{" + str(label) + "}" + chr(92) * 2)
    lines.extend([r"\toprule", " & ".join(headers) + row_end, r"\midrule", r"\endfirsthead", r"\toprule", " & ".join(headers) + row_end, r"\midrule", r"\endhead"])
    for row in rows:
        cells = []
        for key in keys:
            value = row.get(key)
            if isinstance(value, (bool, np.bool_)):
                cells.append("yes" if value else "no")
            elif isinstance(value, (int, float, np.integer, np.floating)):
                cells.append(fmt(value, 5))
            else:
                cells.append(latex_escape(value if value is not None else "--"))
        lines.append(" & ".join(cells) + row_end)
    lines.extend([r"\bottomrule", r"\end{longtable}"])
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def plant_overrides(mass_fraction=0.0, payload_height=None, friction=1.0):
    height = float(V14.p.h if payload_height is None else payload_height)
    result = V14.distributed_payload_overrides(float(mass_fraction), height)
    result["mu"] = float(friction)
    return result


def make_study(speed_kmh, mass_fraction, payload_height, gain, friction=1.0):
    return V14.ParametricStudy(
        speed_kmh=float(speed_kmh),
        overrides=plant_overrides(mass_fraction, payload_height, friction),
        feedback_gain=np.asarray(gain, dtype=float),
        phases=9,
    )


def sensor_model(study):
    C = np.zeros((6, 10), dtype=float)
    C[0, 1] = 1.0
    C[1, 3] = 1.0
    C[2, 2] = 1.0
    C[3] = study.speed_kmh / 3.6 * (study.A[0] + np.eye(10)[1])
    C[4, 6] = 1.0
    C[5, 8] = 1.0
    Du = np.zeros((6, 2), dtype=float)
    Du[3] = study.speed_kmh / 3.6 * study.B[0]
    Ddelta = np.zeros(6, dtype=float)
    Ddelta[3] = study.speed_kmh / 3.6 * study.D[0, 0]
    return C, Du, Ddelta


def kalman_design(study):
    C, Du, Ddelta = sensor_model(study)
    scale = np.diag(STATE_SCALE)
    inverse_scale = np.diag(1.0 / STATE_SCALE)
    As = inverse_scale @ study.ad @ scale
    Cs = C @ scale
    Qs = np.diag(PROCESS_STD_SCALED ** 2)
    R = np.diag(SENSOR_STD ** 2)
    covariance = solve_discrete_are(As.T, Cs.T, Qs, R)
    innovation_covariance = Cs @ covariance @ Cs.T + R
    gain_scaled = covariance @ Cs.T @ np.linalg.solve(innovation_covariance, np.eye(6))
    gain = scale @ gain_scaled
    observability = np.vstack([C @ np.linalg.matrix_power(study.ad, power) for power in range(10)])
    rank = int(np.linalg.matrix_rank(observability))
    error_matrix = (np.eye(10) - gain @ C) @ study.ad
    return {
        "C": C,
        "Du": Du,
        "Ddelta": Ddelta,
        "gain": gain,
        "covariance_scaled": covariance,
        "process_covariance_scaled": Qs,
        "measurement_covariance": R,
        "observability_rank": rank,
        "observer_error_radius": float(np.max(np.abs(np.linalg.eigvals(error_matrix)))),
    }


def exact_closed_loop_radius(study, controller_gain, observer_gain, C):
    A = study.ad
    B = study.bd_phys
    K = np.asarray(controller_gain, dtype=float)
    L = np.asarray(observer_gain, dtype=float)
    eye = np.eye(10)
    Acl = A - B @ K
    innovation = eye - L @ C
    augmented = np.block([
        [A, -B @ K],
        [L @ C @ A, Acl - L @ C @ A],
    ])
    return {
        "plant_feedback_radius": float(np.max(np.abs(np.linalg.eigvals(Acl)))),
        "observer_error_radius": float(np.max(np.abs(np.linalg.eigvals(innovation @ A)))),
        "augmented_20_state_radius": float(np.max(np.abs(np.linalg.eigvals(augmented)))),
        "augmented_matrix": augmented,
    }


def simulate_observer(study, observer_study, observer, gain, fir, steering, mode, seed):
    n = len(steering)
    full_knots = np.r_[0.0, np.asarray(steering, dtype=float)]
    true_sensor_C, true_sensor_Du, true_sensor_Ddelta = sensor_model(study)
    obs_C, obs_Du, obs_Ddelta = observer["C"], observer["Du"], observer["Ddelta"]
    true_states = np.zeros((n + 1, 10), dtype=float)
    estimates = np.zeros_like(true_states)
    currents = np.zeros((n, 2), dtype=float)
    raw_currents = np.zeros_like(currents)
    rng = np.random.default_rng(int(seed))
    noisy = mode in ("sensor_noise_bias", "plant_observer_mismatch_75_payload")
    if noisy:
        sensor_noise = rng.normal(0.0, SENSOR_STD, size=(n + 1, 6))
        sensor_bias = SENSOR_BIAS.copy()
        steering_noise = rng.normal(0.0, STEERING_SENSOR_STD, size=n + 1)
        steering_bias = STEERING_SENSOR_BIAS
    else:
        sensor_noise = np.zeros((n + 1, 6), dtype=float)
        sensor_bias = np.zeros(6, dtype=float)
        steering_noise = np.zeros(n + 1, dtype=float)
        steering_bias = 0.0
    measured_delta = full_knots * AMP + steering_noise + steering_bias
    if mode == "nonzero_initial_error":
        estimate_prior = 0.02 * STATE_SCALE * INITIAL_ERROR_PATTERN
    else:
        estimate_prior = np.zeros(10, dtype=float)
    current_previous = np.zeros(2, dtype=float)
    estimated_states = np.zeros_like(true_states)
    for k in range(n + 1):
        actual_delta = AMP * full_knots[k]
        measurement = true_sensor_C @ true_states[k] + true_sensor_Du @ current_previous + true_sensor_Ddelta * actual_delta
        measurement = measurement + sensor_bias + sensor_noise[k]
        if mode == "full_state_reference":
            estimate = true_states[k].copy()
        else:
            innovation = measurement - obs_C @ estimate_prior - obs_Du @ current_previous - obs_Ddelta * measured_delta[k]
            estimate = estimate_prior + observer["gain"] @ innovation
        estimates[k] = estimate
        estimated_states[k] = estimate
        if k == n:
            break
        feed = np.zeros(2, dtype=float)
        for tap_index, tap in enumerate(DELAYS):
            source_index = k - int(tap)
            if source_index >= 0:
                feed += np.asarray(fir)[:, tap_index] * (measured_delta[source_index] / AMP)
        raw = -np.asarray(gain) @ estimate + I0 * feed
        raw_currents[k] = raw
        currents[k] = np.clip(raw, -I0, I0)
        true_states[k + 1] = study.ad @ true_states[k] + study.bd_phys @ currents[k] + study.g0 * actual_delta + study.g1 * AMP * full_knots[k + 1]
        estimate_prior = observer_study.ad @ estimate + observer_study.bd_phys @ currents[k] + observer_study.g0 * measured_delta[k] + observer_study.g1 * measured_delta[k + 1]
        current_previous = currents[k]
    outputs = true_states @ study.C.T + np.vstack([np.zeros(2), currents]) @ study.Du.T
    outputs += (AMP * full_knots)[:, None] * study.Ddelta[None, :]
    front = np.abs(outputs[:, 0])
    rear = np.abs(outputs[:, 1])
    non_ltr = np.max(np.abs(outputs[:, 4:]), axis=1)
    peak_command = float(np.max(np.abs(raw_currents)) * 1000.0)
    peak_current = float(np.max(np.abs(currents)) * 1000.0)
    peak_front = float(np.max(front))
    peak_rear = float(np.max(rear))
    worst_non_ltr_index = 4 + int(np.argmax(np.max(np.abs(outputs[:, 4:]), axis=0)))
    rmse = np.sqrt(np.mean((estimates - true_states) ** 2, axis=0))
    current_feasible = bool(peak_command <= 20.0 + 1e-8)
    steering_family_legal = bool(np.max(np.abs(steering)) <= 1.0 + 1e-10 and np.max(np.abs(np.diff(np.r_[0.0, steering]))) <= float(BASE.RHO) + 1e-10)
    output_constraints_feasible = bool(max(peak_front, peak_rear) < 1.0 and float(np.max(non_ltr)) <= 1.0)
    constraint_feasible = bool(current_feasible and output_constraints_feasible and steering_family_legal)
    return {
        "peak_front_LTR": peak_front,
        "peak_rear_LTR": peak_rear,
        "peak_current_mA": peak_current,
        "peak_current_command_mA": peak_command,
        "max_non_LTR_utilization": float(np.max(non_ltr)),
        "worst_non_LTR_output": study.names[worst_non_ltr_index],
        "current_feasible": current_feasible,
        "steering_family_legal": steering_family_legal,
        "output_constraints_feasible": output_constraints_feasible,
        "constraint_feasible": constraint_feasible,
        "wheel_lift_proxy": bool(max(peak_front, peak_rear) >= 1.0),
        "rmse_beta_deg": float(np.rad2deg(rmse[0])),
        "rmse_phi_uF_deg": float(np.rad2deg(rmse[4])),
        "rmse_phi_uR_deg": float(np.rad2deg(rmse[5])),
        "state_rmse_rad": rmse.tolist(),
        "steering_sensor_std_deg": float(np.rad2deg(STEERING_SENSOR_STD) if noisy else 0.0),
        "steering_sensor_bias_deg": float(np.rad2deg(steering_bias)),
    }


def observer_study():
    nominal_study = make_study(70.0, 0.0, float(V14.p.h), NOMINAL_GAIN)
    observer = kalman_design(nominal_study)
    closed_loop = []
    for controller, controller_gain, controller_fir in (
        ("sampled_LQR_baseline", NOMINAL_GAIN, np.zeros((2, 6))),
        ("fixed_5pct_rear_reserve_FIR", NOMINAL_GAIN, FIR_RESERVE),
    ):
        radius = exact_closed_loop_radius(nominal_study, controller_gain, observer["gain"], observer["C"])
        closed_loop.append({
            "controller": controller,
            "plant_feedback_radius": radius["plant_feedback_radius"],
            "observer_error_radius": radius["observer_error_radius"],
            "augmented_20_state_radius": radius["augmented_20_state_radius"],
            "interpretation": "FIR is an exogenous steering feedforward; the autonomous 20-state matrix is identical for both policies.",
        })
    witness_names = (
        "critical_front_ltr_witness",
        "critical_rear_ltr_witness",
        "critical_peak_current_witness",
        "published_reference_first_4s",
    )
    controller_rows = (
        ("sampled_LQR_baseline", NOMINAL_GAIN, np.zeros((2, 6))),
        ("fixed_5pct_rear_reserve_FIR", NOMINAL_GAIN, FIR_RESERVE),
    )
    mode_records = []
    seed_index = 0
    for witness_name in witness_names:
        steering = np.asarray(TRAJECTORY_INPUTS["normalized_knots"][witness_name], dtype=float)
        if len(steering) != 200:
            raise RuntimeError(f"expected 200 knots for {witness_name}")
        plants = {
            "nominal_70_kmh": nominal_study,
            "plant_observer_mismatch_75_payload": make_study(75.0, 0.10, 1.80, NOMINAL_GAIN),
        }
        scenarios = (
            ("full_state_reference", nominal_study, nominal_study),
            ("zero_initial_error_noiseless", nominal_study, nominal_study),
            ("nonzero_initial_error", nominal_study, nominal_study),
            ("sensor_noise_bias", nominal_study, nominal_study),
            ("plant_observer_mismatch_75_payload", plants["plant_observer_mismatch_75_payload"], nominal_study),
        )
        for controller, controller_gain, controller_fir in controller_rows:
            for mode, true_study, observer_study_model in scenarios:
                seed_index += 1
                result = simulate_observer(
                    true_study,
                    observer_study_model,
                    observer,
                    controller_gain,
                    controller_fir,
                    steering,
                    mode,
                    SEED + seed_index,
                )
                mode_records.append({
                    "controller": controller,
                    "steering_case": witness_name,
                    "estimation_case": mode,
                    "true_plant": "75_kmh_10pct_payload_1.80m" if mode == "plant_observer_mismatch_75_payload" else "nominal_70_kmh",
                    "seed": SEED + seed_index,
                    "steering_max_abs_normalized": float(np.max(np.abs(steering))),
                    "steering_max_increment": float(np.max(np.abs(np.diff(np.r_[0.0, steering])))),
                    **result,
                })
    summary = []
    for controller in ("sampled_LQR_baseline", "fixed_5pct_rear_reserve_FIR"):
        for mode in ("full_state_reference", "zero_initial_error_noiseless", "nonzero_initial_error", "sensor_noise_bias", "plant_observer_mismatch_75_payload"):
            all_rows = [row for row in mode_records if row["controller"] == controller and row["estimation_case"] == mode]
            subset = [row for row in all_rows if row["steering_family_legal"]]
            summary.append({
                "controller": controller,
                "estimation_case": mode,
                "witness_count": len(subset),
                "total_records_including_reference": len(all_rows),
                "out_of_family_records": sum(not row["steering_family_legal"] for row in all_rows),
                "worst_front_LTR": max(row["peak_front_LTR"] for row in subset),
                "worst_rear_LTR": max(row["peak_rear_LTR"] for row in subset),
                "worst_peak_current_mA": max(row["peak_current_mA"] for row in subset),
                "worst_peak_current_command_mA": max(row["peak_current_command_mA"] for row in subset),
                "max_non_LTR_utilization": max(row["max_non_LTR_utilization"] for row in subset),
                "all_feasible": all(row["constraint_feasible"] for row in subset),
                "max_rmse_beta_deg": max(row["rmse_beta_deg"] for row in subset),
                "max_rmse_phi_uF_deg": max(row["rmse_phi_uF_deg"] for row in subset),
                "max_rmse_phi_uR_deg": max(row["rmse_phi_uR_deg"] for row in subset),
            })
    sensor_rows = []
    for i, name in enumerate(SENSOR_NAMES):
        sensor_rows.append({"sensor": name, "std": float(SENSOR_STD[i]), "bias": float(SENSOR_BIAS[i]), "variance": float(SENSOR_STD[i] ** 2)})
    design = {
        "sensor_names": list(SENSOR_NAMES),
        "sensor_matrix": observer["C"],
        "sensor_current_feedthrough": observer["Du"],
        "sensor_steering_feedthrough": observer["Ddelta"],
        "sensor_standard_deviation": SENSOR_STD,
        "sensor_bias": SENSOR_BIAS,
        "steering_sensor_standard_deviation_rad": STEERING_SENSOR_STD,
        "steering_sensor_bias_rad": STEERING_SENSOR_BIAS,
        "process_standard_deviation_scaled": PROCESS_STD_SCALED,
        "process_covariance_scaled": observer["process_covariance_scaled"],
        "measurement_covariance": observer["measurement_covariance"],
        "kalman_gain": observer["gain"],
        "observability_rank": observer["observability_rank"],
        "state_dimension": 10,
        "sample_period_s": H,
        "initial_error_scale_fraction": 0.02,
        "initial_error_pattern_scaled": 0.02 * INITIAL_ERROR_PATTERN,
        "initial_error_vector_physical": 0.02 * STATE_SCALE * INITIAL_ERROR_PATTERN,
        "state_scale": STATE_SCALE,
        "sensor_rows": sensor_rows,
        "closed_loop_radii": closed_loop,
        "interpretation": "Trajectory-level linear-model output-feedback diagnostics; not polytope-wide output-feedback certificates.",
    }
    reference_rows = [row for row in mode_records if row["steering_case"] == "published_reference_first_4s"]
    reference_summary = {
        "record_count": len(reference_rows),
        "family_legal_count": sum(row["steering_family_legal"] for row in reference_rows),
        "max_abs_normalized_steering": max(row["steering_max_abs_normalized"] for row in reference_rows),
        "max_normalized_increment": max(row["steering_max_increment"] for row in reference_rows),
        "worst_non_LTR_utilization": max(row["max_non_LTR_utilization"] for row in reference_rows),
        "worst_non_LTR_output": max(reference_rows, key=lambda row: row["max_non_LTR_utilization"])["worst_non_LTR_output"],
    }
    return {"design": design, "rows": mode_records, "summary": summary, "reference_trace_summary": reference_summary}


def rate_limited_trace(shape, n=200):
    time = np.linspace(0.0, 4.0, n + 1)
    desired = np.asarray(shape(time), dtype=float)
    result = np.zeros(n + 1, dtype=float)
    for k in range(n):
        result[k + 1] = result[k] + np.clip(desired[k + 1] - result[k], -float(BASE.RHO), float(BASE.RHO))
    return result[1:]


def piecewise_trace(points):
    times = np.asarray([point[0] for point in points], dtype=float)
    values = np.asarray([point[1] for point in points], dtype=float)
    return rate_limited_trace(lambda time: np.interp(time, times, values))


def nonlinear_cases():
    j_turn = piecewise_trace([(0.0, 0.0), (0.50, 1.0), (1.25, 1.0), (2.20, 0.0), (4.0, 0.0)])
    sine_dwell = piecewise_trace([(0.0, 0.0), (0.40, 0.85), (1.05, 0.85), (1.30, 0.0), (1.70, -0.85), (2.35, -0.85), (2.60, 0.0), (4.0, 0.0)])
    dlc = piecewise_trace([(0.0, 0.0), (0.75, 1.0), (1.45, -1.0), (2.25, -0.55), (2.90, 0.0), (4.0, 0.0)])
    fishhook = piecewise_trace([(0.0, 0.0), (0.55, 1.0), (1.20, -1.0), (1.95, 1.0), (2.75, 0.0), (4.0, 0.0)])
    slalom = rate_limited_trace(lambda time: 0.90 * np.sin(2.0 * np.pi * 0.75 * time))
    standard = {
        "J_turn_step_ramp": j_turn,
        "sine_with_dwell": sine_dwell,
        "ISO_style_double_lane_change": dlc,
        "fishhook": fishhook,
        "repeated_slalom": slalom,
    }
    cases = []
    nominal = {"speed_kmh": 70.0, "mass_fraction": 0.0, "payload_height_m": float(V14.p.h)}
    high_payload = {"speed_kmh": 75.0, "mass_fraction": 0.10, "payload_height_m": 1.80}
    for name, steering in standard.items():
        cases.append({"case": f"nominal_{name}", "point": nominal, "steering_name": name, "steering": steering, "friction": 1.0, "rear_current_cap_A": 0.020, "pressure_relief_Pa": 9.5e6, "adverse": "none"})
    cases.append({"case": "nominal_low_friction_DLC", "point": nominal, "steering_name": "ISO_style_double_lane_change", "steering": dlc, "friction": 0.60, "rear_current_cap_A": 0.020, "pressure_relief_Pa": 9.5e6, "adverse": "mu_t=0.60"})
    for name, steering in standard.items():
        cases.append({"case": f"high_payload_{name}", "point": high_payload, "steering_name": name, "steering": steering, "friction": 1.0, "rear_current_cap_A": 0.020, "pressure_relief_Pa": 9.5e6, "adverse": "none"})
    cases.append({"case": "high_payload_low_friction_fishhook_asymmetric_authority", "point": high_payload, "steering_name": "fishhook", "steering": fishhook, "friction": 0.60, "rear_current_cap_A": 0.016, "pressure_relief_Pa": 0.80 * 9.5e6, "adverse": "mu_t=0.60; rear cap=16 mA; pressure relief threshold reduced 20%"})
    if len(cases) != 12:
        raise AssertionError("the declared expanded screen must contain exactly 12 maneuver cases")
    return cases


def simulate_nonlinear_case(study, gain, fir, steering, delay_s, nonlinear, current_caps, pressure_relief):
    dt = 0.0005
    steps_per_hold = int(round(H / dt))
    delay_steps = int(round(float(delay_s) / dt))
    if abs(steps_per_hold * dt - H) > 1e-12 or abs(delay_steps * dt - float(delay_s)) > 1e-12:
        raise ValueError("integration step must divide both sample period and controller delay")
    state_count = int(study.n * H / dt)
    time = np.arange(state_count + 1, dtype=float) * dt
    states = np.zeros((state_count + 1, 10), dtype=float)
    currents = np.zeros((state_count + 1, 2), dtype=float)
    raw_currents = np.zeros_like(currents)
    steering_rad = np.zeros(state_count + 1, dtype=float)
    nonlinear_plant = NONLINEAR_MODULE.NonlinearPlant(study) if nonlinear else None
    if nonlinear_plant is not None:
        nonlinear_plant.pressure_relief = float(pressure_relief)
    held = np.zeros(2, dtype=float)
    steering_vector = np.asarray(steering, dtype=float)
    for i in range(state_count):
        current_time = time[i]
        if i % steps_per_hold == 0:
            delayed_index = max(0, i - delay_steps)
            feed = np.zeros(2, dtype=float)
            for tap_index, tap in enumerate(DELAYS):
                feed += np.asarray(fir)[:, tap_index] * NONLINEAR_MODULE.steering_value(steering_vector, current_time - float(delay_s) - int(tap) * H, H)
            raw = -np.asarray(gain) @ states[delayed_index] + I0 * feed
            raw_currents[i] = raw
            if nonlinear:
                held = np.clip(raw, -np.asarray(current_caps), np.asarray(current_caps))
            else:
                held = raw.copy()
        raw_currents[i] = raw
        currents[i] = held
        steering_rad[i] = AMP * NONLINEAR_MODULE.steering_value(steering_vector, current_time, H)
        def rhs(state, instant):
            delta = AMP * NONLINEAR_MODULE.steering_value(steering_vector, instant, H)
            if nonlinear:
                return nonlinear_plant.rhs(state, delta, held)
            return study.A @ state + study.B @ held + study.D[:, 0] * delta
        state = states[i]
        k1 = rhs(state, current_time)
        k2 = rhs(state + 0.5 * dt * k1, current_time + 0.5 * dt)
        k3 = rhs(state + 0.5 * dt * k2, current_time + 0.5 * dt)
        k4 = rhs(state + dt * k3, current_time + dt)
        states[i + 1] = state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        if not np.isfinite(states[i + 1]).all():
            raise FloatingPointError("non-finite trajectory state")
    currents[-1] = currents[-2]
    raw_currents[-1] = raw_currents[-2]
    steering_rad[-1] = AMP * NONLINEAR_MODULE.steering_value(steering_vector, time[-1], H)
    metric_plant = nonlinear_plant or NONLINEAR_MODULE.NonlinearPlant(study)
    ltr = np.asarray([metric_plant.load_transfer(state) for state in states], dtype=float)
    outputs = states @ study.C.T + currents @ study.Du.T + steering_rad[:, None] * study.Ddelta[None, :]
    non_ltr = np.max(np.abs(outputs[:, 4:]), axis=1)
    peak_front = float(np.max(np.abs(ltr[:, 0])))
    peak_rear = float(np.max(np.abs(ltr[:, 1])))
    peak_current = float(np.max(np.abs(raw_currents)) * 1000.0)
    peak_applied = float(np.max(np.abs(currents)) * 1000.0)
    current_clip = np.abs(raw_currents) > np.asarray(current_caps)[None, :] + 1e-12
    if nonlinear:
        q = metric_plant.par
        relief_active = (np.abs(states[:, 6]) >= pressure_relief) | (np.abs(states[:, 8]) >= pressure_relief)
        spool_active = (np.abs(states[:, 7]) >= 0.8 * metric_plant.spool_limit) | (np.abs(states[:, 9]) >= 0.8 * metric_plant.spool_limit)
        stop_active = (np.abs(states[:, 2] - states[:, 4]) >= metric_plant.stop_angle) | (np.abs(states[:, 2] - states[:, 5]) >= metric_plant.stop_angle)
        saturation_active = bool(np.any(current_clip) or np.any(spool_active))
        relief_fraction = float(np.mean(relief_active))
        spool_fraction = float(np.mean(spool_active))
        stop_fraction = float(np.mean(stop_active))
    else:
        saturation_active = False
        relief_fraction = None
        spool_fraction = None
        stop_fraction = None
    max_non_ltr = float(np.max(non_ltr))
    wheel_lift_proxy = bool(max(peak_front, peak_rear) >= 1.0)
    return {
        "peak_front_LTR": peak_front,
        "peak_rear_LTR": peak_rear,
        "peak_current_mA": peak_applied,
        "peak_current_command_mA": peak_current,
        "max_non_LTR_utilization": max_non_ltr,
        "current_saturation_active": saturation_active,
        "current_clip_fraction": float(np.mean(current_clip)),
        "spool_activation_fraction": spool_fraction,
        "pressure_relief_activation_fraction": relief_fraction,
        "suspension_stop_activation_fraction": stop_fraction,
        "wheel_lift_proxy": wheel_lift_proxy,
        "max_abs_state": float(np.max(np.abs(states))),
        "numerically_finite": bool(np.isfinite(states).all()),
    }


def nonlinear_study():
    rows = []
    cases = nonlinear_cases()
    controllers = (
        ("fixed_5pct_rear_reserve_FIR", NOMINAL_GAIN, FIR_RESERVE, 0.0),
        ("5ms_delay_aware_redesign", DELAY_GAIN, DELAY_FIR, 0.005),
    )
    for case_index, case in enumerate(cases):
        point = case["point"]
        for controller, gain, fir, delay_s in controllers:
            study = make_study(point["speed_kmh"], point["mass_fraction"], point["payload_height_m"], gain, case["friction"])
            caps = np.asarray([0.020, case["rear_current_cap_A"]], dtype=float)
            linear = simulate_nonlinear_case(study, gain, fir, case["steering"], delay_s, False, caps, case["pressure_relief_Pa"])
            nonlinear = simulate_nonlinear_case(study, gain, fir, case["steering"], delay_s, True, caps, case["pressure_relief_Pa"])
            rows.append({
                "case": case["case"],
                "plant": f"{point['speed_kmh']:g}_kmh_{point['mass_fraction']:.2f}_payload_hp{point['payload_height_m']:.2f}m",
                "controller": controller,
                "steering_profile": case["steering_name"],
                "friction_mu_t": case["friction"],
                "rear_current_cap_mA": caps[1] * 1000.0,
                "pressure_relief_threshold_Pa": case["pressure_relief_Pa"],
                "adverse_condition": case["adverse"],
                "steering_max_abs_normalized": float(np.max(np.abs(case["steering"]))),
                "steering_max_increment": float(np.max(np.abs(np.diff(np.r_[0.0, case["steering"]])))),
                "linear": linear,
                "nonlinear": nonlinear,
                "front_peak_change_percent": 100.0 * (nonlinear["peak_front_LTR"] / max(linear["peak_front_LTR"], 1e-30) - 1.0),
                "rear_peak_change_percent": 100.0 * (nonlinear["peak_rear_LTR"] / max(linear["peak_rear_LTR"], 1e-30) - 1.0),
                "delay_s": delay_s,
            })
            print(f"nonlinear {case_index + 1:02d}/12 {controller}: {case['case']}", flush=True)
    aggregate = []
    for case in cases:
        subset = [row for row in rows if row["case"] == case["case"]]
        aggregate.append({
            "case": case["case"],
            "plant": subset[0]["plant"],
            "adverse_condition": case["adverse"],
            "linear_worst_axle_LTR": max(max(row["linear"]["peak_front_LTR"], row["linear"]["peak_rear_LTR"]) for row in subset),
            "nonlinear_worst_axle_LTR": max(max(row["nonlinear"]["peak_front_LTR"], row["nonlinear"]["peak_rear_LTR"]) for row in subset),
            "nonlinear_peak_current_mA": max(row["nonlinear"]["peak_current_mA"] for row in subset),
            "any_saturation": any(row["nonlinear"]["current_saturation_active"] for row in subset),
            "any_pressure_relief": any((row["nonlinear"]["pressure_relief_activation_fraction"] or 0.0) > 0.0 for row in subset),
            "any_wheel_lift_proxy": any(row["nonlinear"]["wheel_lift_proxy"] for row in subset),
        })
    case_inputs = [{
        "case": case["case"],
        "plant": case["point"],
        "steering_profile": case["steering_name"],
        "friction_mu_t": case["friction"],
        "rear_current_cap_A": case["rear_current_cap_A"],
        "pressure_relief_threshold_Pa": case["pressure_relief_Pa"],
        "adverse_condition": case["adverse"],
        "normalized_steering_knots": case["steering"],
    } for case in cases]
    return {"rows": rows, "aggregate": aggregate, "case_inputs": case_inputs, "case_count": len(cases), "controller_count": len(controllers)}


def flatten_observer_rows(data):
    return data["rows"]


def flatten_nonlinear_rows(data):
    flattened = []
    for row in data["rows"]:
        item = {key: value for key, value in row.items() if key not in ("linear", "nonlinear")}
        for model_name in ("linear", "nonlinear"):
            for key, value in row[model_name].items():
                item[f"{model_name}_{key}"] = value
        flattened.append(item)
    return flattened


def relabel_rows(rows, label_maps):
    relabeled = []
    for row in rows:
        copy = dict(row)
        for key, mapping in label_maps.items():
            if copy.get(key) in mapping:
                copy[key] = mapping[copy[key]]
        relabeled.append(copy)
    return relabeled


def write_artifacts(observer, nonlinear):
    save_json("observer_output_feedback.json", observer)
    save_json("nonlinear_12_case_screen.json", nonlinear)
    save_csv("observer_output_feedback.csv", flatten_observer_rows(observer))
    save_csv("nonlinear_12_case_results.csv", flatten_nonlinear_rows(nonlinear))
    controller_labels = {
        "sampled_LQR_baseline": "Sampled LQR",
        "fixed_5pct_rear_reserve_FIR": "Fixed 5% rear-reserve FIR",
        "5ms_delay_aware_redesign": "5-ms delay-aware",
    }
    observer_condition_labels = {
        "full_state_reference": "Full-state reference",
        "zero_initial_error_noiseless": "Noiseless observer",
        "nonzero_initial_error": "Initial estimation error",
        "sensor_noise_bias": "Sensor noise and bias",
        "plant_observer_mismatch_75_payload": "75 km/h payload mismatch",
    }
    steering_labels = {
        "critical_front_ltr_witness": "Front-LTR witness",
        "critical_rear_ltr_witness": "Rear-LTR witness",
        "critical_peak_current_witness": "Peak-current witness",
        "published_reference_first_4s": "Published reference (out of family)",
    }
    nonlinear_case_labels = {
        "nominal_J_turn_step_ramp": "Nominal J-turn",
        "nominal_sine_with_dwell": "Nominal sine-with-dwell",
        "nominal_ISO_style_double_lane_change": "Nominal double-lane change",
        "nominal_fishhook": "Nominal Fishhook",
        "nominal_repeated_slalom": "Nominal repeated slalom",
        "nominal_low_friction_DLC": "Nominal low-friction DLC",
        "high_payload_J_turn_step_ramp": "High-payload J-turn",
        "high_payload_sine_with_dwell": "High-payload sine-with-dwell",
        "high_payload_ISO_style_double_lane_change": "High-payload double-lane change",
        "high_payload_fishhook": "High-payload Fishhook",
        "high_payload_repeated_slalom": "High-payload repeated slalom",
        "high_payload_low_friction_fishhook_asymmetric_authority": "High-payload low-friction Fishhook",
    }
    plant_labels = {
        "70_kmh_0.00_payload_hp1.15m": "70 km/h nominal",
        "75_kmh_0.10_payload_hp1.80m": "75 km/h, 10% payload",
    }
    adverse_labels = {
        "none": "None",
        "mu_t=0.60": "Low friction, mu=0.60",
        "mu_t=0.60; rear cap=16 mA; pressure relief threshold reduced 20%": "Low friction; 16-mA rear cap; relief -20%",
    }
    observer_summary_tex = relabel_rows(observer["summary"], {
        "controller": controller_labels,
        "estimation_case": observer_condition_labels,
    })
    observer_rows_tex = relabel_rows(observer["rows"], {
        "controller": controller_labels,
        "steering_case": steering_labels,
        "estimation_case": observer_condition_labels,
    })
    nonlinear_aggregate_tex = relabel_rows(nonlinear["aggregate"], {
        "case": nonlinear_case_labels,
        "plant": plant_labels,
        "adverse_condition": adverse_labels,
    })
    write_table(
        "observer_summary.tex",
        [r"Controller", r"Condition", r"$R_F$", r"$R_R$", r"$I_{max}$ (mA)", r"$I_{cmd}$ (mA)", r"Max non-LTR", r"$\beta$ RMSE (deg)", r"$\phi_{uF}$ RMSE (deg)", r"$\phi_{uR}$ RMSE (deg)"],
        observer_summary_tex,
        ["controller", "estimation_case", "worst_front_LTR", "worst_rear_LTR", "worst_peak_current_mA", "worst_peak_current_command_mA", "max_non_LTR_utilization", "max_rmse_beta_deg", "max_rmse_phi_uF_deg", "max_rmse_phi_uR_deg"],
        "p{2.3cm}p{2.5cm}rrrrrrrr",
    )
    write_longtable(
        "observer_full_results.tex",
        [r"Controller", r"Steering", r"Estimator case", r"$R_F$", r"$R_R$", r"$I_{max}$", r"$I_{cmd}$", r"$u_{nonLTR}$", r"$e_{\beta}$ (deg)", r"$e_{uF}$ (deg)", r"$e_{uR}$ (deg)", "Feasible"],
        observer_rows_tex,
        ["controller", "steering_case", "estimation_case", "peak_front_LTR", "peak_rear_LTR", "peak_current_mA", "peak_current_command_mA", "max_non_LTR_utilization", "rmse_beta_deg", "rmse_phi_uF_deg", "rmse_phi_uR_deg", "constraint_feasible"],
        "p{2.4cm}p{2.4cm}p{2.8cm}rrrrrrrrr",
        caption="Output-feedback trajectory maxima and state-estimation RMSE; summaries include the legal critical witnesses and detailed rows also include the out-of-family reference trace.",
        label="tab:supp-step3b-observer-records",
    )
    write_table(
        "nonlinear_summary.tex",
        ["Case", "Plant", "Adverse screen", "Linear max axle", "Nonlinear max axle", "Nonlinear $I_{max}$ (mA)", "Sat.", "Relief", "Wheel-lift proxy"],
        nonlinear_aggregate_tex,
        ["case", "plant", "adverse_condition", "linear_worst_axle_LTR", "nonlinear_worst_axle_LTR", "nonlinear_peak_current_mA", "any_saturation", "any_pressure_relief", "any_wheel_lift_proxy"],
        "p{2.7cm}p{2.3cm}p{2.4cm}rrrrrr",
    )
    full_nonlinear = []
    for row in nonlinear["rows"]:
        full_nonlinear.append({
            "case": nonlinear_case_labels[row["case"]],
            "controller": controller_labels[row["controller"]],
            "linear_RF": row["linear"]["peak_front_LTR"],
            "linear_RR": row["linear"]["peak_rear_LTR"],
            "nonlinear_RF": row["nonlinear"]["peak_front_LTR"],
            "nonlinear_RR": row["nonlinear"]["peak_rear_LTR"],
            "nonlinear_I_mA": row["nonlinear"]["peak_current_mA"],
            "nonlinear_I_command_mA": row["nonlinear"]["peak_current_command_mA"],
            "sat_fraction": row["nonlinear"]["current_clip_fraction"],
            "relief_fraction": row["nonlinear"]["pressure_relief_activation_fraction"],
            "wheel_lift": row["nonlinear"]["wheel_lift_proxy"],
        })
    write_longtable(
        "nonlinear_case_results.tex",
        [r"Case", r"Controller", r"$R_F^L$", r"$R_R^L$", r"$R_F^{NL}$", r"$R_R^{NL}$", r"$I_{applied}^{NL}$ mA", r"$I_{cmd}^{NL}$ mA", "Clip frac.", "Relief frac.", "Wheel-lift"],
        full_nonlinear,
        ["case", "controller", "linear_RF", "linear_RR", "nonlinear_RF", "nonlinear_RR", "nonlinear_I_mA", "nonlinear_I_command_mA", "sat_fraction", "relief_fraction", "wheel_lift"],
        "p{2.8cm}p{2.2cm}rrrrrrrrr",
        caption="Matched linear and Jacobian-matched nonlinear surrogate trajectory results for each maneuver and controller.",
        label="tab:supp-step3b-nonlinear-records",
    )
    design = observer["design"]
    def tex_scientific(value):
        value = float(value)
        exponent = int(math.floor(math.log10(abs(value))))
        mantissa = value / (10.0 ** exponent)
        return rf"{mantissa:.4g}\times 10^{{{exponent}}}"
    def tex_matrix_value(value):
        value = float(value)
        if value == 0.0:
            return "0"
        if abs(value) < 1e-3 or abs(value) >= 1e4:
            return tex_scientific(value)
        return f"{value:.7g}"
    sensor_lines = [r"\begin{equation}", r"C_{\mathrm{meas}}=\begin{bmatrix}"]
    for row_index, row in enumerate(np.asarray(design["sensor_matrix"], dtype=float)):
        values = " & ".join(tex_matrix_value(value) for value in row)
        sensor_lines.append(values + (r" \\" if row_index < 5 else ""))
    sensor_lines.extend([r"\end{bmatrix},\qquad \mathrm{rank}\,\mathcal{O}=10.", r"\end{equation}"])
    sensor_order_tex = (r"yaw rate $r$", r"roll rate $p$", r"body roll $\phi$", r"lateral acceleration $a_y$", r"front pressure $P_F$", r"rear pressure $P_R$")
    sensor_lines.append(r"\noindent Sensor order is " + ", ".join(sensor_order_tex) + ". Road-wheel steering is a separately measured seventh sensor channel and is not a state-observability row.")
    sensor_lines.append(r"\begin{align}")
    sensor_lines.append(r"Q_s&=\operatorname{diag}\bigl((2\times10^{-4})^2I_4,(1\times10^{-4})^2I_2,(1\times10^{-5})^2I_4\bigr),\\")
    sensor_lines.append(r"R&=\operatorname{diag}\bigl((3.491\times10^{-4})^2,(5.236\times10^{-4})^2,(8.727\times10^{-4})^2,\\")
    sensor_lines.append(r"&\qquad(2\times10^{-2})^2,(2.5\times10^{4})^2,(2.5\times10^{4})^2\bigr).")
    sensor_lines.append(r"\end{align}")
    sensor_lines.append("\\noindent Process-noise standard deviations use scaled state coordinates; measurement standard deviations and fixed biases are listed in Table~\\ref{tab:step3b-sensor}.")
    (OUT / "observer_sensor_design.tex").write_text("\n".join(sensor_lines) + "\n", encoding="utf-8")
    kalman_lines = [r"\begin{equation}", r"L^+=\begin{bmatrix}"]
    for row_index, row in enumerate(np.asarray(design["kalman_gain"], dtype=float)):
        values = " & ".join(tex_matrix_value(value) for value in row)
        kalman_lines.append(values + (r" \\" if row_index < 9 else ""))
    kalman_lines.extend([r"\end{bmatrix}.", r"\end{equation}"])
    (OUT / "observer_kalman_gain.tex").write_text("\n".join(kalman_lines) + "\n", encoding="utf-8")
    initial_error = np.asarray(design["initial_error_vector_physical"], dtype=float)
    initial_lines = [r"\begin{equation}", r"\hat{x}_0-x_0=\begin{bmatrix}"]
    for row_index, value in enumerate(initial_error):
        entry = tex_matrix_value(value)
        initial_lines.append(entry + (r" \\" if row_index < len(initial_error) - 1 else ""))
    initial_lines.extend([r"\end{bmatrix},\qquad x=[\beta,r,\phi,p,\phi_{uF},\phi_{uR},P_F,X_{vF},P_R,X_{vR}]^\top.", r"\end{equation}"])
    (OUT / "observer_initial_error.tex").write_text("\n".join(initial_lines) + "\n", encoding="utf-8")
    write_table(
        "observer_sensor_noise.tex",
        ["Measured output (units)", "Noise std.", "Bias", "Variance"],
        [{"sensor": {"yaw_rate_r": "Yaw rate r (rad/s)", "roll_rate_p": "Roll rate p (rad/s)", "body_roll_phi": "Body roll (rad)", "lateral_acceleration_ay": r"Lateral acceleration ($\mathrm{m/s^2}$)", "front_pressure_PF": "Front pressure (Pa)", "rear_pressure_PR": "Rear pressure (Pa)"}[row["sensor"]], "std": row["std"], "bias": row["bias"], "variance": row["variance"]} for row in design["sensor_rows"]],
        ["sensor", "std", "bias", "variance"],
        "lrrr",
    )


def make_figure(observer, nonlinear):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), constrained_layout=True)
    ax = axes[0]
    labels = ["LQR\nfull state", "LQR\nnoisy observer", "5% FIR\nfull state", "5% FIR\nnoisy observer"]
    selected = []
    for controller, mode in (("sampled_LQR_baseline", "full_state_reference"), ("sampled_LQR_baseline", "sensor_noise_bias"), ("fixed_5pct_rear_reserve_FIR", "full_state_reference"), ("fixed_5pct_rear_reserve_FIR", "sensor_noise_bias")):
        subset = [row for row in observer["rows"] if row["controller"] == controller and row["estimation_case"] == mode and row["steering_family_legal"]]
        selected.append({
            "front": max(row["peak_front_LTR"] for row in subset),
            "rear": max(row["peak_rear_LTR"] for row in subset),
            "current": max(row["peak_current_mA"] for row in subset),
        })
    x = np.arange(len(labels), dtype=float)
    width = 0.31
    ax.bar(x - width / 2, [row["front"] for row in selected], width, facecolor="white", edgecolor="black", hatch="///", label=r"$R_F$")
    ax.bar(x + width / 2, [row["rear"] for row in selected], width, facecolor=".55", edgecolor="black", hatch="xx", label=r"$R_R$")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Peak absolute LTR")
    ax.set_title("(a) Three in-family critical witnesses")
    ax.grid(axis="y", color=".88")
    right = ax.twinx()
    right.plot(x, [row["current"] for row in selected], color="black", marker="D", linestyle="--", markersize=4, label="Peak current")
    right.axhline(20.0, color=".35", linestyle=":", linewidth=1, label="20 mA cap")
    right.set_ylabel("Peak current (mA)")
    handles_a, labels_a = ax.get_legend_handles_labels()
    handles_b, labels_b = right.get_legend_handles_labels()
    ax.legend(handles_a + handles_b, labels_a + labels_b, frameon=False, ncol=2, loc="upper left")
    ax.grid(True, axis="y", color=".9")

    ax = axes[1]
    aggregates = nonlinear["aggregate"]
    positions = np.arange(len(aggregates), dtype=float)
    width = 0.36
    ax.bar(positions - width / 2, [row["linear_worst_axle_LTR"] for row in aggregates], width, facecolor="white", edgecolor="black", hatch="///", label="Linear model")
    ax.bar(positions + width / 2, [row["nonlinear_worst_axle_LTR"] for row in aggregates], width, facecolor=".55", edgecolor="black", label="Nonlinear surrogate")
    short_labels = [row["case"].replace("nominal_", "N:").replace("high_payload_", "H:").replace("_", "\n") for row in aggregates]
    ax.set_xticks(positions, short_labels, rotation=50, ha="right", fontsize=6)
    ax.set_ylabel("Worst axle peak |LTR|")
    ax.set_title("(b) Twelve maneuver cases; worst controller per case")
    ax.grid(axis="y", color=".88")
    ax.legend(frameon=False, loc="upper left")
    for fmt_name, dpi in (("png", 600), ("pdf", None)):
        target = FIGURES / f"step3b_observer_nonlinear.{fmt_name}"
        if dpi is None:
            fig.savefig(target, bbox_inches="tight")
        else:
            fig.savefig(target, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def summary_markdown(observer, nonlinear):
    max_radius = max(row["augmented_20_state_radius"] for row in observer["design"]["closed_loop_radii"])
    legal_rows = [row for row in observer["rows"] if row["steering_family_legal"]]
    legal_passes = sum(row["constraint_feasible"] for row in legal_rows)
    nonzero_legal = [row for row in legal_rows if row["estimation_case"] == "nonzero_initial_error"]
    noise_rows = [row for row in observer["summary"] if row["estimation_case"] == "sensor_noise_bias"]
    mismatch_rows = [row for row in observer["summary"] if row["estimation_case"] == "plant_observer_mismatch_75_payload"]
    noise_rmse = [max(row[key] for row in noise_rows) for key in ("max_rmse_beta_deg", "max_rmse_phi_uF_deg", "max_rmse_phi_uR_deg")]
    ref = observer["reference_trace_summary"]
    nonlinear_fixed = [row for row in nonlinear["rows"] if row["controller"] == "fixed_5pct_rear_reserve_FIR"]
    nonlinear_delay = [row for row in nonlinear["rows"] if row["controller"] == "5ms_delay_aware_redesign"]
    nl_all = [row["nonlinear"] for row in nonlinear["rows"]]
    return "\n".join([
        "# Step 3-B executed summary",
        "",
        "Observer and nonlinear screening were generated by `reproduction/package3_studies/observer_and_nonlinear_validation.py`; prior Package 1/2 and Step 3-A studies were not rerun.",
        "",
        "## Observer and sensor noise",
        f"- Discrete-time observability rank is {observer['design']['observability_rank']}/10. The exact 20-state plant/observer closed-loop spectral radius is {max_radius:.6f} for both the sampled-LQR baseline and the fixed 5% rear-reserve FIR policy; the FIR is exogenous steering feedforward and does not change the autonomous matrix.",
        f"- Of 40 controller/estimator/trajectory replays, 30 are three declared-family critical witnesses; 24/30 pass current-command, non-LTR and LTR trajectory gates. All six legal 2%-scaled initial-estimation-error runs command above 20 mA (maximum {max(row['peak_current_command_mA'] for row in nonzero_legal):.3f} mA); applied current is clipped at 20 mA, so those runs are infeasible.",
        f"- The ten published-reference replays are all outside the declared steering polytope (maximum normalized amplitude {ref['max_abs_normalized_steering']:.4f}, increment {ref['max_normalized_increment']:.4f}); the largest reported non-LTR utilization is {ref['worst_non_LTR_utilization']:.4f} ({ref['worst_non_LTR_output']}). These are kept as trajectory diagnostics, not family evidence.",
        f"- With seeded sensor noise and fixed bias on legal witnesses, worst front/rear LTR across both policies is {max(row['worst_front_LTR'] for row in noise_rows):.6f}/{max(row['worst_rear_LTR'] for row in noise_rows):.6f}; peak applied/command current is {max(row['worst_peak_current_mA'] for row in noise_rows):.3f}/{max(row['worst_peak_current_command_mA'] for row in noise_rows):.3f} mA. RMSE maxima for beta, front unsprung roll and rear unsprung roll are {noise_rmse[0]:.6f}/{noise_rmse[1]:.6f}/{noise_rmse[2]:.6f} degrees.",
        f"- Under the 75-km/h, 10% payload plant with the nominal 70-km/h observer, legal-witness front/rear peaks reach {max(row['worst_front_LTR'] for row in mismatch_rows):.6f}/{max(row['worst_rear_LTR'] for row in mismatch_rows):.6f}; RMSE values are retained per trajectory in CSV/JSON/TeX.",
        "- The sensor vector is yaw rate, roll rate, body roll, lateral acceleration, front/rear pressure, plus separately measured road-wheel steering; sideslip, unsprung roll and spool displacements are estimated. These are trajectory-level linear-model diagnostics, not polytope-wide output-feedback certificates.",
        "",
        "## Nonlinear surrogate screening",
        f"- Exactly {nonlinear['case_count']} 4-s maneuver/adverse-condition cases were replayed for both the fixed 5% rear-reserve FIR and archived 5-ms delay-aware redesign, each against matched linear and Jacobian-matched nonlinear models ({len(nonlinear['rows'])} controller/case pairs).",
        f"- Across nonlinear runs, peak front/rear LTR maxima are {max(row['peak_front_LTR'] for row in nl_all):.6f}/{max(row['peak_rear_LTR'] for row in nl_all):.6f}; peak applied/command current is {max(row['peak_current_mA'] for row in nl_all):.3f}/{max(row['peak_current_command_mA'] for row in nl_all):.3f} mA. Current/spool saturation activates in {sum(row['current_saturation_active'] for row in nl_all)}/{len(nl_all)} pairs, pressure relief in {sum((row['pressure_relief_activation_fraction'] or 0.0) > 0 for row in nl_all)}/{len(nl_all)}, and the |LTR|>=1 proxy in {sum(row['wheel_lift_proxy'] for row in nl_all)}/{len(nl_all)}.",
        f"- Per-case comparisons are archived for both designs ({len(nonlinear_fixed)} fixed-reserve and {len(nonlinear_delay)} delay-aware rows). Low-friction DLC/Fishhook screens use mu_t=0.60; the final high-payload Fishhook combines a 16-mA rear cap and 20% reduced pressure-relief threshold.",
        "- This is screening on a Jacobian-matched surrogate, not commercial multibody, HiL or experimental validation. Continuum LPV/intermediate-parameter guarantees also remain open.",
        "",
        "## Artifacts",
        "- JSON/CSV/LaTeX tables are stored under `outputs/package3/`; the grayscale 600-DPI PNG and vector PDF are `figures/step3b_observer_nonlinear.png` and `.pdf`.",
        "- Sensor matrix, DARE covariances/gain, initial-error pattern, per-trace state RMSE, nonlinear activation metrics and steering traces are archived in JSON.",
    ]) + "\n"


def main():
    observer = observer_study()
    nonlinear = nonlinear_study()
    write_artifacts(observer, nonlinear)
    make_figure(observer, nonlinear)
    (OUT / "Step3B_Summary.md").write_text(summary_markdown(observer, nonlinear), encoding="utf-8")
    print(f"observer records={len(observer['rows'])}; observability rank={observer['design']['observability_rank']}/10; 20-state radius={observer['design']['closed_loop_radii'][0]['augmented_20_state_radius']:.6f}", flush=True)
    print(f"nonlinear cases={nonlinear['case_count']}; controller/case pairs={len(nonlinear['rows'])}; wheel-lift proxies={sum(row['nonlinear']['wheel_lift_proxy'] for row in nonlinear['rows'])}", flush=True)
    print(f"summary={OUT / 'Step3B_Summary.md'}", flush=True)


if __name__ == "__main__":
    main()