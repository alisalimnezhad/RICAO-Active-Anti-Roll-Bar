from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_2a")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
AFTER = HERE.parents[1]
WORKSPACE = HERE.parents[3]
OUT = AFTER / "outputs" / "package2"
FIGURES = AFTER / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

V14_PATH = WORKSPACE / "Github_RICAO" / "certified_aarb_v14_combined_robustness" / "study.py"
SPEC = importlib.util.spec_from_file_location("step2a_readonly_v14", V14_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load archived read-only model: {V14_PATH}")
V14 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = V14
SPEC.loader.exec_module(V14)
BASE = V14.v4.v3.base
PARAM = V14.p
P0 = {name: float(getattr(PARAM, name)) for name in (
    "ms", "muf", "mur", "m", "lf", "lr", "lw", "h", "rh", "hu", "v", "g",
    "Ixx", "Ixz", "Izz", "kf", "kr", "ktf", "ktr", "bf", "br", "Cf", "Cr",
    "L_ACT", "kAOf", "kAOr", "T_A", "T_B", "ARM_LENGTH",
)}
NOMINAL_GAIN, FIR_RESERVE_5 = V14.nominal_assets()
ORIGINAL_FIR_PATH = WORKSPACE / "Github_RICAO" / "certified_aarb_v4" / "outputs" / "fixed_rear_protected_coefficients.csv"
FIR_ORIGINAL = np.loadtxt(ORIGINAL_FIR_PATH, delimiter=",").reshape(2, 6)
PHASES = 21
REAR_PHASES = 81
I0 = float(BASE.I0)
ROW_END = " " + chr(92) * 2


def clean(value):
    if isinstance(value, np.ndarray):
        return [clean(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return clean(value.item())
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(clean(row.get(key)), separators=(",", ":")) if isinstance(row.get(key), (list, tuple, dict, np.ndarray)) else clean(row.get(key)) for key in fields})


def number(value, digits=5):
    if value is None or not np.isfinite(float(value)):
        return "--"
    return f"{float(value):.{digits}f}"


def tex_cell(value):
    text = str(value).replace("_", " ")
    for source, replacement in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("$", r"\$")):
        text = text.replace(source, replacement)
    return text


def header_text(key):
    labels = {
        "arm_m": r"$\ell_a$ (m)", "moment_arm_m": r"$\ell_a$ (m)",
        "speed_kmh": r"$v$ (km/h)", "delta_x_m": r"$\Delta x_p$ (m)",
        "delta_y_m": r"$\Delta y_p$ (m)", "spectral_radius": r"$\rho$",
        "fixed_rho": r"$\rho_P$ fixed", "matched_lqr_rho": r"$\rho$ matched LQR",
        "U_front": r"$U_F$", "U_rear": r"$U_R$",
        "fixed_U_front": r"$U_F$ fixed", "fixed_U_rear": r"$U_R$ fixed",
        "matched_lqr_U_front": r"$U_F$ matched", "matched_lqr_U_rear": r"$U_R$ matched",
        "rear_margin_percent": r"Rear margin (\%)",
        "fixed_rear_margin_percent": r"Rear margin (\%)",
        "max_non_ltr_utilization": "Max non-LTR utilization",
        "fixed_max_non_ltr_utilization": "Max non-LTR utilization",
        "static_front_LTR": r"$R_{F,0}$", "static_rear_LTR": r"$R_{R,0}$",
        "combined_front_peak": r"$|R_{F,0}|+U_F$", "combined_rear_peak": r"$|R_{R,0}|+U_R$",
        "positive_roll_perturbation_rad": r"$\phi_u$ (rad)",
        "front_gravity_torque_same_axis_Nm": r"$M_{x,F}$ (N m)",
        "rear_gravity_torque_same_axis_Nm": r"$M_{x,R}$ same axis (N m)",
        "rear_source_torque_as_printed_Nm": r"$M_{x,R}$ printed (N m)",
        "rear_torque_difference_Nm": r"$\Delta M_{x,R}$ (N m)",
        "controller": "controller", "case": "rear-parameter case", "trace": "trace",
        "fixed_peak_current_mA": r"$I_{\max}$ fixed (mA)",
        "matched_lqr_peak_current_mA": r"$I_{\max}$ LQR (mA)",
        "fixed_max_non_ltr_utilization": "fixed max. utilization",
        "matched_lqr_max_non_ltr_utilization": "LQR max. utilization",
        "peak_current_mA": r"$I_{\max}$ (mA)",
        "max_non_ltr_utilization": "max. utilization",
        "static_body_roll_deg": r"$\phi_0$ (deg)",
        "static_front_LTR": r"$R_{F,0}$", "static_rear_LTR": r"$R_{R,0}$",
        "original_spectral_radius": r"$\rho_{old}$",
        "original_rear_upper": r"$U_R^{old}$",
        "original_rear_margin_percent": r"$m_R^{old}$ (\%)",
        "redesigned_spectral_radius": r"$\rho_{new}$",
        "redesigned_rear_upper": r"$U_R^{new}$",
        "redesigned_rear_margin_percent": r"$m_R^{new}$ (\%)",
        "baseline_rear_feasible_lower": r"baseline $L_R$",
        "gravity_sign_convention": "rear sign",
        "delta_rho_sym_minus_published": r"$\Delta\rho$",
        "delta_U_front_sym_minus_published": r"$\Delta U_F$",
        "delta_U_rear_sym_minus_published": r"$\Delta U_R$",
        "min_sample_spacing_s": r"$\Delta t_{min}$ (s)",
        "median_sample_spacing_s": r"median $\Delta t$ (s)",
        "max_sample_spacing_s": r"$\Delta t_{max}$ (s)",
        "min_nonzero_adjacent_abs_ordinate_step": r"min. $|\Delta y|$",
        "median_adjacent_abs_ordinate_step": r"median $|\Delta y|$",
        "printed_reference_RMS": "printed RMS",
        "reconstructed_model_RMS": "model RMS",
        "error_vs_printed_RMS_percent": r"RMS error (\%)",
        "perturbation_time_bound_s": "time jitter bound (s)",
        "perturbation_ordinate_bound": "ordinate jitter bound",
        "perturbed_reference_RMS_p05": "RMS p05",
        "perturbed_reference_RMS_median": "RMS median",
        "perturbed_reference_RMS_p95": "RMS p95",
        "perturbed_error_vs_model_p05_percent": r"error p05 (\%)",
        "perturbed_error_vs_model_p95_percent": r"error p95 (\%)",
        "perturbations": "records", "seed": "seed",
    }
    return labels.get(key, tex_cell(key))


def write_tabular(path: Path, columns: list[tuple[str, str]], rows: list[dict], *, long=False, caption=None, label=None, digits=5):
    aligns = "@{}" + "".join(align for _, align in columns) + "@{}"
    headers = [header_text(key) for key, _ in columns]
    lines = [r"\scriptsize" if long else r"\small"]
    if long:
        lines += [rf"\begin{{longtable}}{{{aligns}}}"]
        if caption:
            lines += [rf"\caption{{{caption}}}\label{{{label}}}\\"]
        lines += [r"\toprule", " & ".join(headers) + ROW_END, r"\midrule", r"\endfirsthead", r"\toprule", " & ".join(headers) + ROW_END, r"\midrule", r"\endhead", r"\midrule", rf"\multicolumn{{{len(columns)}}}{{r}}{{Continued on next page}}\\", r"\endfoot", r"\bottomrule", r"\endlastfoot"]
    else:
        lines += [rf"\begin{{tabular}}{{{aligns}}}", r"\toprule", " & ".join(headers) + ROW_END, r"\midrule"]
    for row in rows:
        values = []
        for header, _ in columns:
            key = header
            raw = row.get(key)
            if raw is None:
                values.append("--")
            elif isinstance(raw, (float, int, np.floating, np.integer)):
                values.append(number(raw, digits))
            else:
                values.append(tex_cell(raw))
        lines.append(" & ".join(values) + ROW_END)
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}" if long else r"\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_study(speed_kmh: float, overrides: dict | None = None, gain=None, label=None):
    return V14.ParametricStudy(
        speed_kmh=float(speed_kmh), overrides=dict(overrides or {}),
        feedback_gain=None if gain is None else np.asarray(gain, dtype=float),
        phases=9, label=label,
    )


def support_metrics(study, fir, phases=PHASES):
    rho = float(study.rho_closed)
    record = {
        "spectral_radius": rho,
        "stable": bool(np.isfinite(rho) and rho < 1.0),
        "support_phase_count": int(phases),
        "support_status": "skipped_unstable" if not (np.isfinite(rho) and rho < 1.0) else "not_run",
    }
    if not record["stable"]:
        return record, None
    evaluated = study.evaluate(np.asarray(fir, dtype=float).reshape(-1), phases=int(phases))
    upper = np.asarray(evaluated["continuous_upper"], dtype=float)
    record.update({
        "support_status": "ok",
        "U_front": float(upper[0]),
        "U_rear": float(upper[1]),
        "peak_front_current_mA": float(upper[2] * I0 * 1000.0),
        "peak_rear_current_mA": float(upper[3] * I0 * 1000.0),
        "peak_current_mA": float(max(upper[2], upper[3]) * I0 * 1000.0),
        "max_non_ltr_utilization": float(np.max(upper[2:])),
        "grid_front": float(evaluated["grid_upper"][0]),
        "grid_rear": float(evaluated["grid_upper"][1]),
        "intersample_front": float(evaluated["interpolation_correction"][0]),
        "intersample_rear": float(evaluated["interpolation_correction"][1]),
        "phase_primal": np.asarray(evaluated["phase_primal"], dtype=float),
    })
    return record, evaluated


def paired_case(speed_kmh, overrides, label, phases=PHASES, fixed_gain=NOMINAL_GAIN, fixed_fir=FIR_RESERVE_5, redesign_baseline=False):
    proposed = make_study(speed_kmh, overrides, fixed_gain, label + ":fixed-5pct")
    baseline_gain = None if redesign_baseline else fixed_gain
    baseline = make_study(speed_kmh, overrides, baseline_gain, label + ":sampled-LQR-baseline")
    proposed_result, _ = support_metrics(proposed, fixed_fir, phases)
    baseline_result, _ = support_metrics(baseline, np.zeros((2, 6)), phases)
    margin = None
    if proposed_result["stable"] and baseline_result["stable"]:
        lower = float(np.max(baseline_result["phase_primal"][:, 1]))
        upper = float(proposed_result["U_rear"])
        margin = {
            "baseline_feasible_lower": lower,
            "proposed_continuous_upper": upper,
            "absolute_margin": lower - upper,
            "relative_margin_percent": 100.0 * (lower - upper) / lower if lower > 0 else None,
        }
    proposed_result.pop("phase_primal", None)
    baseline_result.pop("phase_primal", None)
    return proposed, baseline, proposed_result, baseline_result, margin


def payload_overrides(mass_fraction, payload_height, dx=0.0, dy=0.0):
    fraction = float(mass_fraction)
    payload_mass = fraction * P0["ms"]
    sprung_new = P0["ms"] + payload_mass
    h_new = (P0["ms"] * P0["h"] + payload_mass * float(payload_height)) / sprung_new
    x_sprung = payload_mass * float(dx) / sprung_new
    y_sprung = payload_mass * float(dy) / sprung_new
    x_body = -x_sprung
    y_body = -y_sprung
    z_body = P0["h"] - h_new
    x_payload = float(dx) - x_sprung
    y_payload = float(dy) - y_sprung
    z_payload = float(payload_height) - h_new
    inertia_xx = (
        P0["Ixx"] * (1.0 + fraction)
        + P0["ms"] * (y_body * y_body + z_body * z_body)
        + payload_mass * (y_payload * y_payload + z_payload * z_payload)
    )
    inertia_zz = (
        P0["Izz"] * (1.0 + fraction)
        + P0["ms"] * (x_body * x_body + y_body * y_body)
        + payload_mass * (x_payload * x_payload + y_payload * y_payload)
    )
    inertia_xz = (
        P0["Ixz"] * (1.0 + fraction)
        + P0["ms"] * x_body * z_body
        + payload_mass * x_payload * z_payload
    )
    total_mass = P0["m"] + payload_mass
    total_x_shift = payload_mass * float(dx) / total_mass
    lf_new = P0["lf"] - total_x_shift
    lr_new = P0["lr"] + total_x_shift
    values = {
        "ms": sprung_new,
        "m": total_mass,
        "h": h_new,
        "lf": lf_new,
        "lr": lr_new,
        "Ixx": inertia_xx,
        "Ixz": inertia_xz,
        "Izz": inertia_zz,
    }
    wheelbase = lf_new + lr_new
    loads = {
        "static_front_normal_load_N": total_mass * P0["g"] * lr_new / wheelbase,
        "static_rear_normal_load_N": total_mass * P0["g"] * lf_new / wheelbase,
        "total_cg_longitudinal_shift_m": total_x_shift,
        "sprung_cg_lateral_shift_m": y_sprung,
        "payload_mass_kg": payload_mass,
    }
    return values, loads


def static_closed_loop_offset(study, roll_moment_nm):
    model = study.model
    force = np.zeros(model["E"].shape[0])
    force[2] = float(roll_moment_nm)
    forcing = np.linalg.solve(model["E"], force)
    closed_continuous = study.A - study.B @ study.K
    state = -np.linalg.solve(closed_continuous, forcing)
    current = -study.K @ state
    ltr = study.C[:2] @ state
    return {
        "static_body_roll_deg": float(np.rad2deg(state[2])),
        "static_front_LTR": float(ltr[0]),
        "static_rear_LTR": float(ltr[1]),
        "static_front_current_mA": float(current[0] * 1000.0),
        "static_rear_current_mA": float(current[1] * 1000.0),
        "static_state": state,
    }


def skeleton_payloads():
    return (
        (0.0, P0["h"], "nominal"),
        (0.10, P0["h"], "payload-low"),
        (0.10, 1.80, "payload-high"),
    )


def run_lact_study():
    nominal_rows = []
    skeleton_rows = []
    for arm in (0.40, 0.45, 0.50, 0.55, 0.60):
        overrides = {"L_ACT": arm}
        label = f"l_a={arm:.2f}m;70kmh;nominal"
        _, _, fixed, matched, margin = paired_case(70.0, overrides, label, phases=PHASES, redesign_baseline=True)
        nominal_rows.append({
            "moment_arm_m": arm,
            "fixed_rho": fixed["spectral_radius"],
            "fixed_stable": fixed["stable"],
            "fixed_U_front": fixed.get("U_front"),
            "fixed_U_rear": fixed.get("U_rear"),
            "fixed_peak_current_mA": fixed.get("peak_current_mA"),
            "fixed_max_non_ltr_utilization": fixed.get("max_non_ltr_utilization"),
            "fixed_rear_margin_percent": None if margin is None else margin["relative_margin_percent"],
            "matched_lqr_rho": matched["spectral_radius"],
            "matched_lqr_stable": matched["stable"],
            "matched_lqr_U_front": matched.get("U_front"),
            "matched_lqr_U_rear": matched.get("U_rear"),
            "matched_lqr_peak_current_mA": matched.get("peak_current_mA"),
            "matched_lqr_max_non_ltr_utilization": matched.get("max_non_ltr_utilization"),
            "rear_margin_absolute": None if margin is None else margin["absolute_margin"],
            "rear_margin_baseline_lower": None if margin is None else margin["baseline_feasible_lower"],
            "rear_margin_proposed_upper": None if margin is None else margin["proposed_continuous_upper"],
        })
        for speed in (50.0, 62.5, 75.0):
            for fraction, height, payload_label in skeleton_payloads():
                payload_override = V14.distributed_payload_overrides(fraction, height)
                payload_override["L_ACT"] = arm
                for controller_name, gain in (("fixed_5pct_rear_reserve", NOMINAL_GAIN), ("matched_sampled_LQR", None)):
                    study = make_study(speed, payload_override, gain, f"{arm:.2f}:{speed:g}:{payload_label}:{controller_name}")
                    skeleton_rows.append({
                        "moment_arm_m": arm,
                        "speed_kmh": speed,
                        "payload_case": payload_label,
                        "controller": controller_name,
                        "spectral_radius": float(study.rho_closed),
                        "stable": bool(np.isfinite(study.rho_closed) and study.rho_closed < 1.0),
                        "support_lp": "not_run_stability_screen_only",
                    })
        print(f"completed l_a={arm:.2f} m; nominal support and 9-plant stability screen", flush=True)
    return nominal_rows, skeleton_rows


def run_payload_studies():
    longitudinal = []
    for speed in (50.0, 70.0, 75.0):
        for dx in (-0.60, -0.30, 0.0, 0.30, 0.60):
            overrides, loads = payload_overrides(0.10, 1.80, dx=dx, dy=0.0)
            label = f"longitudinal dx={dx:+.2f}m; v={speed:g}kmh"
            proposed, baseline, fixed, matched, margin = paired_case(speed, overrides, label)
            for controller, values in (("fixed_5pct_rear_reserve", fixed), ("sampled_LQR_baseline", matched)):
                longitudinal.append({
                    "speed_kmh": speed,
                    "payload_mass_fraction": 0.10,
                    "payload_height_m": 1.80,
                    "delta_x_m": dx,
                    "controller": controller,
                    "spectral_radius": values["spectral_radius"],
                    "stable": values["stable"],
                    "support_status": values["support_status"],
                    "U_front": values.get("U_front"),
                    "U_rear": values.get("U_rear"),
                    "peak_current_mA": values.get("peak_current_mA"),
                    "max_non_ltr_utilization": values.get("max_non_ltr_utilization"),
                    "rear_margin_percent": margin["relative_margin_percent"] if controller == "fixed_5pct_rear_reserve" and margin else None,
                    "rear_margin_absolute": margin["absolute_margin"] if controller == "fixed_5pct_rear_reserve" and margin else None,
                    "static_front_LTR": 0.0,
                    "static_rear_LTR": 0.0,
                    "combined_front_peak": values.get("U_front"),
                    "combined_rear_peak": values.get("U_rear"),
                    **loads,
                    "l_F_m": overrides["lf"],
                    "l_R_m": overrides["lr"],
                    "Ixx_kgm2": overrides["Ixx"],
                    "Ixz_kgm2": overrides["Ixz"],
                    "Izz_kgm2": overrides["Izz"],
                })
        print(f"completed longitudinal payload offsets at {speed:g} km/h", flush=True)

    lateral = []
    for speed in (50.0, 70.0, 75.0):
        for dy in (0.0, 0.10, 0.20, 0.30):
            overrides, loads = payload_overrides(0.10, 1.80, dx=0.0, dy=dy)
            payload_moment = -loads["payload_mass_kg"] * P0["g"] * dy
            label = f"lateral dy={dy:.2f}m; v={speed:g}kmh"
            proposed, baseline, fixed, matched, margin = paired_case(speed, overrides, label)
            for controller, study, values in (
                ("fixed_5pct_rear_reserve", proposed, fixed),
                ("sampled_LQR_baseline", baseline, matched),
            ):
                static = static_closed_loop_offset(study, payload_moment) if values["stable"] else None
                static_front = None if static is None else static["static_front_LTR"]
                static_rear = None if static is None else static["static_rear_LTR"]
                lateral.append({
                    "speed_kmh": speed,
                    "payload_mass_fraction": 0.10,
                    "payload_height_m": 1.80,
                    "delta_y_m": dy,
                    "external_roll_moment_Nm": payload_moment,
                    "controller": controller,
                    "spectral_radius": values["spectral_radius"],
                    "stable": values["stable"],
                    "support_status": values["support_status"],
                    "U_front": values.get("U_front"),
                    "U_rear": values.get("U_rear"),
                    "peak_current_mA": values.get("peak_current_mA"),
                    "max_non_ltr_utilization": values.get("max_non_ltr_utilization"),
                    "rear_margin_percent": margin["relative_margin_percent"] if controller == "fixed_5pct_rear_reserve" and margin else None,
                    "static_body_roll_deg": None if static is None else static["static_body_roll_deg"],
                    "static_front_LTR": static_front,
                    "static_rear_LTR": static_rear,
                    "static_front_current_mA": None if static is None else static["static_front_current_mA"],
                    "static_rear_current_mA": None if static is None else static["static_rear_current_mA"],
                    "combined_front_peak": None if static_front is None or values.get("U_front") is None else abs(static_front) + values["U_front"],
                    "combined_rear_peak": None if static_rear is None or values.get("U_rear") is None else abs(static_rear) + values["U_rear"],
                    **loads,
                    "l_F_m": overrides["lf"],
                    "l_R_m": overrides["lr"],
                    "Ixx_kgm2": overrides["Ixx"],
                    "Ixz_kgm2": overrides["Ixz"],
                    "Izz_kgm2": overrides["Izz"],
                })
        print(f"completed lateral payload offsets at {speed:g} km/h", flush=True)
    return longitudinal, lateral


def clone_with_symmetrized_rear_gravity(study):
    model = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in study.model.items()}
    model["F"][4, 5] += 2.0 * P0["mur"] * P0["g"] * P0["hu"]
    model["A"] = np.linalg.solve(model["E"], model["F"])
    study.model = model
    study.A = model["A"]
    study.ad, study.bd_phys, study.g0, study.g1 = BASE.foh_zoh_lift(study.A, study.B, study.D, study.h)
    study.bd = study.bd_phys * I0
    study.ac = study.ad - study.bd_phys @ study.K
    study.rho_closed = float(np.max(np.abs(np.linalg.eigvals(study.ac))))
    study._start_maps = study._build_start_maps()
    study._map_cache = {}
    return study


def eigenvalue_payload(values):
    return [{"real": float(value.real), "imag": float(value.imag), "abs": float(abs(value))} for value in values]


def run_sign_check():
    rows = []
    for sign_name in ("published_rear_minus", "symmetrized_rear_plus"):
        study = make_study(70.0, {}, NOMINAL_GAIN, "nominal-sign-check")
        if sign_name == "symmetrized_rear_plus":
            clone_with_symmetrized_rear_gravity(study)
        for controller_name, fir in (("sampled_LQR_baseline", np.zeros((2, 6))), ("selected_5pct_rear_reserve_FIR_20mA", FIR_RESERVE_5)):
            case = study if controller_name != "sampled_LQR_baseline" else make_study(70.0, {}, NOMINAL_GAIN, "nominal-sign-check-lqr")
            if sign_name == "symmetrized_rear_plus" and controller_name == "sampled_LQR_baseline":
                clone_with_symmetrized_rear_gravity(case)
            rho = float(case.rho_closed)
            eig = np.linalg.eigvals(case.ac)
            metrics, _ = support_metrics(case, fir, phases=41)
            rows.append({
                "gravity_sign_convention": sign_name,
                "controller": controller_name,
                "feedback_gain_source": "same frozen nominal sampled-LQR gain for sign-isolated comparison",
                "spectral_radius": rho,
                "stable": metrics["stable"],
                "support_status": metrics["support_status"],
                "U_front": metrics.get("U_front"),
                "U_rear": metrics.get("U_rear"),
                "peak_current_mA": metrics.get("peak_current_mA"),
                "max_non_ltr_utilization": metrics.get("max_non_ltr_utilization"),
                "discrete_closed_loop_eigenvalues": eigenvalue_payload(eig),
            })
    gravity_rows = []
    for angle in (1e-3,):
        gravity_rows.append({
            "positive_roll_perturbation_rad": angle,
            "front_gravity_torque_same_axis_Nm": P0["muf"] * P0["g"] * P0["hu"] * angle,
            "rear_gravity_torque_same_axis_Nm": P0["mur"] * P0["g"] * P0["hu"] * angle,
            "rear_source_torque_as_printed_Nm": -P0["mur"] * P0["g"] * P0["hu"] * angle,
            "rear_torque_difference_Nm": 2.0 * P0["mur"] * P0["g"] * P0["hu"] * angle,
            "convention_note": "For x forward, y left, z up, positive roll about +x and gravity -g e_z, a mass at z=+h_u has y=-h_u*phi and M_x=+m*g*h_u*phi. The source rear sign is opposite unless rear phi uses a reversed local axis; the source does not explicitly declare such a reversal.",
        })
    for row in rows:
        if row["gravity_sign_convention"] == "published_rear_minus":
            other = next(item for item in rows if item["gravity_sign_convention"] == "symmetrized_rear_plus" and item["controller"] == row["controller"])
            row["delta_rho_sym_minus_published"] = other["spectral_radius"] - row["spectral_radius"]
            row["delta_U_front_sym_minus_published"] = None if other.get("U_front") is None or row.get("U_front") is None else other["U_front"] - row["U_front"]
            row["delta_U_rear_sym_minus_published"] = None if other.get("U_rear") is None or row.get("U_rear") is None else other["U_rear"] - row["U_rear"]
    return rows, gravity_rows


def baseline_rear_feasible_lower(study, phases):
    times = np.linspace(0.0, study.h, int(phases))
    maps = study.maps(times)
    combined = study.combine_maps(maps, np.zeros(12))
    feasible = [study.support(combined[phase, 1], return_witness=True)[2] for phase in range(int(phases))]
    return float(max(feasible))


def proposed_rear_continuous_upper(study, fir, phases):
    times = np.linspace(0.0, study.h, int(phases))
    maps = study.maps(times)
    combined = study.combine_maps(maps, np.asarray(fir, dtype=float).reshape(-1))
    corrected = [study.support(combined[phase, 1], return_witness=True)[0] for phase in range(int(phases))]
    spacing = study.h / (int(phases) - 1)
    remainder, _, _ = study._intersample_correction(np.asarray(fir, dtype=float).reshape(-1), spacing)
    return float(max(corrected) + remainder[1])


def run_rear_dynamics():
    payload, _ = payload_overrides(0.05, 1.475)
    base_gain = NOMINAL_GAIN.copy()
    cases = [{"case": "unperturbed", "factors": {}}]
    for field, label in (("kr", "k_R"), ("br", "b_R"), ("ktr", "k_tR"), ("Cr", "C_R")):
        for scale, suffix in ((0.90, "minus10pct"), (1.10, "plus10pct")):
            cases.append({"case": f"{label}_{suffix}", "factors": {field: scale}})
    cases.extend([
        {"case": "all_rear_parameters_minus10pct", "factors": {field: 0.90 for field in ("kr", "br", "ktr", "Cr")} },
        {"case": "all_rear_parameters_plus10pct", "factors": {field: 1.10 for field in ("kr", "br", "ktr", "Cr")} },
    ])
    rows = []
    for case in cases:
        overrides = dict(payload)
        for field in ("kr", "br", "ktr", "Cr"):
            overrides.setdefault(field, P0[field])
        for field, factor in case["factors"].items():
            overrides[field] = P0[field] * factor
        baseline = make_study(75.0, overrides, base_gain, case["case"] + ":lqr-baseline")
        baseline_stable = bool(baseline.rho_closed < 1.0)
        baseline_lower = baseline_rear_feasible_lower(baseline, REAR_PHASES) if baseline_stable else None
        row = {
            "case": case["case"],
            "speed_kmh": 75.0,
            "payload_mass_fraction": 0.05,
            "payload_height_m": 1.475,
            "baseline_spectral_radius": float(baseline.rho_closed),
            "baseline_stable": baseline_stable,
            "baseline_rear_feasible_lower": baseline_lower,
            "parameters": {field: overrides[field] for field in ("kr", "br", "ktr", "Cr")},
        }
        for controller_name, fir in (("original_rear_protected", FIR_ORIGINAL), ("redesigned_5pct_reserve", FIR_RESERVE_5)):
            proposed = make_study(75.0, overrides, base_gain, case["case"] + ":" + controller_name)
            stable = bool(proposed.rho_closed < 1.0)
            prefix = "original" if controller_name == "original_rear_protected" else "redesigned"
            row[prefix + "_spectral_radius"] = float(proposed.rho_closed)
            row[prefix + "_stable"] = stable
            if not (stable and baseline_stable):
                row[prefix + "_support_status"] = "skipped_unstable"
                row[prefix + "_rear_upper"] = None
                row[prefix + "_rear_margin_percent"] = None
                row[prefix + "_absolute_margin"] = None
                continue
            rear_upper = proposed_rear_continuous_upper(proposed, fir, REAR_PHASES)
            absolute_margin = baseline_lower - rear_upper
            row[prefix + "_support_status"] = "ok"
            row[prefix + "_rear_upper"] = rear_upper
            row[prefix + "_rear_margin_percent"] = 100.0 * absolute_margin / baseline_lower if baseline_lower > 0.0 else None
            row[prefix + "_absolute_margin"] = absolute_margin
            row[prefix + "_baseline_lower"] = baseline_lower
        rows.append(row)
        print(f"completed rear-dynamics case {case['case']}", flush=True)
    return rows


def reference_rms(time, value):
    grid = np.linspace(float(time[0]), float(time[-1]), 10001)
    interp = np.interp(grid, time, value)
    return float(np.sqrt(np.trapezoid(interp * interp, grid) / (grid[-1] - grid[0])))


def run_digitization_sensitivity():
    source_dir = WORKSPACE / "validation" / "data"
    report_path = WORKSPACE / "figures" / "new_results" / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    names = ("passive_Rf", "passive_Rr", "LQR1_Rf", "LQR1_Rr", "uf_A", "ur_A")
    printed = report["printed_RMS"]
    modeled = report["RMS"]
    rows = []
    rng = np.random.default_rng(20261208)
    for index, name in enumerate(names):
        path = source_dir / f"reference_{name}.csv"
        array = np.loadtxt(path, delimiter=",", skiprows=1)
        time, values = array[:, 0], array[:, 1]
        dt = np.diff(time)
        dvalue = np.abs(np.diff(values))
        positive = dvalue[dvalue > 0.0]
        median_step = float(np.median(positive))
        time_limit = float(np.min(dt)) * 0.25
        amp_limit = median_step * 0.5
        baseline_rms = reference_rms(time, values)
        perturbed = []
        for _ in range(128):
            shifted_time = time.copy()
            shifted_value = values.copy()
            shifted_time[1:-1] += rng.uniform(-time_limit, time_limit, size=len(time) - 2)
            shifted_value += rng.uniform(-amp_limit, amp_limit, size=len(values))
            shifted_value[0], shifted_value[-1] = values[0], values[-1]
            perturbed.append(reference_rms(shifted_time, shifted_value))
        perturbed = np.asarray(perturbed)
        reference_printed = float(printed[index])
        model_rms = float(modeled[index])
        relative_err = 100.0 * (model_rms - reference_printed) / reference_printed
        error_envelope = 100.0 * (model_rms - perturbed) / perturbed
        rows.append({
            "trace": name,
            "vertex_count": int(len(time)),
            "time_start_s": float(time[0]),
            "time_end_s": float(time[-1]),
            "min_sample_spacing_s": float(dt.min()),
            "median_sample_spacing_s": float(np.median(dt)),
            "max_sample_spacing_s": float(dt.max()),
            "min_nonzero_adjacent_abs_ordinate_step": float(positive.min()),
            "median_adjacent_abs_ordinate_step": median_step,
            "ordinate_range_min": float(values.min()),
            "ordinate_range_max": float(values.max()),
            "polyline_reference_RMS": baseline_rms,
            "printed_reference_RMS": reference_printed,
            "reconstructed_model_RMS": model_rms,
            "error_vs_printed_RMS_percent": relative_err,
            "perturbation_time_bound_s": time_limit,
            "perturbation_ordinate_bound": amp_limit,
            "perturbed_reference_RMS_p05": float(np.percentile(perturbed, 5)),
            "perturbed_reference_RMS_median": float(np.median(perturbed)),
            "perturbed_reference_RMS_p95": float(np.percentile(perturbed, 95)),
            "perturbed_error_vs_model_p05_percent": float(np.percentile(error_envelope, 5)),
            "perturbed_error_vs_model_p95_percent": float(np.percentile(error_envelope, 95)),
            "perturbations": 128,
            "seed": 20261208,
            "method_note": "Sensitivity only, not a confidence interval: internal vertex times jitter independently by +/- one quarter of the minimum recorded interval; ordinates jitter independently by +/- half the median adjacent nonzero ordinate step; endpoints are fixed.",
        })
    return rows


def save_plot(lact_rows, longitudinal_rows, lateral_rows):
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 11, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "figure.dpi": 120})
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6), constrained_layout=True)
    arm = np.asarray([row["moment_arm_m"] for row in lact_rows])
    styles = (
        ("fixed_U_front", "Fixed 5% FIR: front", "-", "o"),
        ("fixed_U_rear", "Fixed 5% FIR: rear", "--", "s"),
        ("matched_lqr_U_front", "Matched LQR: front", ":", "^"),
        ("matched_lqr_U_rear", "Matched LQR: rear", "-.", "D"),
    )
    for key, label, linestyle, marker in styles:
        axes[0].plot(arm, [row[key] for row in lact_rows], color="black", linestyle=linestyle, marker=marker, markersize=4, markerfacecolor="white", label=label)
    axes[0].set_xlabel(r"Effective actuator arm $\ell_a$ (m)")
    axes[0].set_ylabel("Continuous-time LTR upper bound")
    axes[0].set_title("Moment-arm sensitivity (70 km/h)")
    axes[0].grid(True, color="0.85", linewidth=0.5)
    axes[0].legend(frameon=False, loc="best")

    def subset(rows, key, value):
        return sorted((row for row in rows if row["speed_kmh"] == 70.0 and row["controller"] == key), key=lambda row: row[value])
    for ctrl, label, linestyle, marker in (("fixed_5pct_rear_reserve", "Fixed 5% FIR", "-", "o"), ("sampled_LQR_baseline", "Sampled LQR baseline", "--", "s")):
        selected = subset(longitudinal_rows, ctrl, "delta_x_m")
        axes[1].plot([r["delta_x_m"] for r in selected], [max(r["U_front"] or 0.0, r["U_rear"] or 0.0) for r in selected], color="black", linestyle=linestyle, marker=marker, markersize=4, markerfacecolor="white", label=label)
    axes[1].set_xlabel(r"Longitudinal payload offset $\Delta x_p$ (m)")
    axes[1].set_ylabel("Worst-axle transient LTR upper bound")
    axes[1].set_title("Longitudinal placement (70 km/h)")
    axes[1].grid(True, color="0.85", linewidth=0.5)
    axes[1].legend(frameon=False, loc="best")

    for ctrl, label, linestyle, marker in (("fixed_5pct_rear_reserve", "Fixed 5% FIR", "-", "o"), ("sampled_LQR_baseline", "Sampled LQR baseline", "--", "s")):
        selected = subset(lateral_rows, ctrl, "delta_y_m")
        values = [max(r["combined_front_peak"] or 0.0, r["combined_rear_peak"] or 0.0) for r in selected]
        axes[2].plot([r["delta_y_m"] for r in selected], values, color="black", linestyle=linestyle, marker=marker, markersize=4, markerfacecolor="white", label=label)
    axes[2].set_xlabel(r"Lateral payload offset $\Delta y_p$ (m)")
    axes[2].set_ylabel(r"Max axle $|R_{i,0}|+U_i$")
    axes[2].set_title("Lateral placement (70 km/h)")
    axes[2].grid(True, color="0.85", linewidth=0.5)
    axes[2].legend(frameon=False, loc="best")
    fig.savefig(FIGURES / "package2_plant_payload_sensitivity.png", dpi=600, facecolor="white")
    fig.savefig(FIGURES / "package2_plant_payload_sensitivity.pdf", facecolor="white")
    plt.close(fig)


def main():
    lact_rows, skeleton_rows = run_lact_study()
    longitudinal_rows, lateral_rows = run_payload_studies()
    rear_rows = run_rear_dynamics()
    sign_rows, gravity_rows = run_sign_check()
    digitization_rows = run_digitization_sensitivity()

    write_json(OUT / "la_sensitivity.json", {"protocol": {"arm_values_m": [0.40, 0.45, 0.50, 0.55, 0.60], "nominal_speed_kmh": 70.0, "support_phases": PHASES, "skeleton": "3 speeds x 3 V4 design payload cases; stability only"}, "nominal_rows": lact_rows, "skeleton_stability_rows": skeleton_rows})
    write_csv(OUT / "la_sensitivity.csv", lact_rows)
    write_tabular(OUT / "la_sensitivity.tex", [("arm_m", "r"), ("fixed_rho", "r"), ("fixed_U_front", "r"), ("fixed_U_rear", "r"), ("fixed_peak_current_mA", "r"), ("fixed_max_non_ltr_utilization", "r"), ("fixed_rear_margin_percent", "r"), ("matched_lqr_rho", "r"), ("matched_lqr_U_front", "r"), ("matched_lqr_U_rear", "r"), ("matched_lqr_peak_current_mA", "r"), ("matched_lqr_max_non_ltr_utilization", "r")], [{"arm_m":r["moment_arm_m"], **{k:r.get(k) for k in ("fixed_rho", "fixed_U_front", "fixed_U_rear", "fixed_peak_current_mA", "fixed_max_non_ltr_utilization", "fixed_rear_margin_percent", "matched_lqr_rho", "matched_lqr_U_front", "matched_lqr_U_rear")}} for r in lact_rows])
    write_json(OUT / "la_skeleton_stability.json", {"rows": skeleton_rows})
    write_csv(OUT / "la_skeleton_stability.csv", skeleton_rows)
    write_tabular(OUT / "la_skeleton_stability.tex", [("arm_m", "r"), ("speed_kmh", "r"), ("payload_case", "l"), ("controller", "l"), ("spectral_radius", "r"), ("stable", "l")], skeleton_rows, long=True, caption="Sampled-loop stability over the nine design-skeleton plants for each actuator moment arm.", label="tab:step2a-la-skeleton")

    write_json(OUT / "longitudinal_payload_sensitivity.json", {"protocol": {"mass_fraction": 0.10, "payload_height_m": 1.80, "offsets_m": [-0.60, -0.30, 0.0, 0.30, 0.60], "speeds_kmh": [50.0, 70.0, 75.0], "support_phases": PHASES, "sampled_LQR_baseline": "frozen nominal 70 km/h gain, held fixed across payload plants", "cg_shift_assumption": "total-mass longitudinal CG shift is m_p*dx/(m+m_p); sprung inertias use the sprung-body parallel-axis theorem with payload intrinsic inertia scaled as in the archived distributed-payload model"}, "rows": longitudinal_rows})
    write_csv(OUT / "longitudinal_payload_sensitivity.csv", longitudinal_rows)
    payload_columns = [("speed_kmh", "r"), ("delta_x_m", "r"), ("controller", "l"), ("spectral_radius", "r"), ("U_front", "r"), ("U_rear", "r"), ("peak_current_mA", "r"), ("max_non_ltr_utilization", "r"), ("rear_margin_percent", "r"), ("static_front_LTR", "r"), ("static_rear_LTR", "r"), ("combined_front_peak", "r"), ("combined_rear_peak", "r")]
    write_tabular(OUT / "longitudinal_payload_sensitivity.tex", payload_columns, longitudinal_rows, long=True, caption="Longitudinal payload placement sensitivity. Bounds use the exact archived support-LP and intersample-remainder evaluator; the frozen nominal sampled-LQR gain is retained on each plant.", label="tab:step2a-longitudinal")

    write_json(OUT / "lateral_payload_sensitivity.json", {"protocol": {"mass_fraction": 0.10, "payload_height_m": 1.80, "offsets_m": [0.0, 0.10, 0.20, 0.30], "speeds_kmh": [50.0, 70.0, 75.0], "support_phases": PHASES, "sampled_LQR_baseline": "frozen nominal 70 km/h gain, held fixed across payload plants", "static_bias": "closed-loop equilibrium under M_x=-m_p*g*Delta y with zero steering; transient U is independently bounded and combined by |R_i0|+U_i"}, "rows": lateral_rows})
    write_csv(OUT / "lateral_payload_sensitivity.csv", lateral_rows)
    lateral_columns = [("speed_kmh", "r"), ("delta_y_m", "r"), ("controller", "l"), ("spectral_radius", "r"), ("static_body_roll_deg", "r"), ("static_front_LTR", "r"), ("static_rear_LTR", "r"), ("U_front", "r"), ("U_rear", "r"), ("combined_front_peak", "r"), ("combined_rear_peak", "r"), ("peak_current_mA", "r"), ("max_non_ltr_utilization", "r"), ("rear_margin_percent", "r")]
    write_tabular(OUT / "lateral_payload_sensitivity.tex", lateral_columns, lateral_rows, long=True, caption="Lateral payload placement with closed-loop static equilibrium bias and affine worst-case transient superposition.", label="tab:step2a-lateral")

    write_json(OUT / "rear_dynamics_sensitivity.json", {"protocol": {"evaluation_point": "75 km/h, mu=0.05, hp=1.475 m (archived original-margin limiting plant; redesigned controller 5.1479% bank minimum occurs at mu=0.10, hp=1.80 m)", "one_at_a_time": "each of k_R,b_R,k_tR,C_R at +/-10%", "combined_cases": "all four rear parameters jointly at -10% and +10%", "rear_phases": REAR_PHASES, "controller_gains": "frozen nominal sampled-LQR gain; original and reserve-5% FIR banks", "gate": "spectral-radius check precedes support LP; unstable loops are skipped"}, "rows": rear_rows})
    write_csv(OUT / "rear_dynamics_sensitivity.csv", rear_rows)
    rear_cols = [("case", "l"), ("original_spectral_radius", "r"), ("original_rear_upper", "r"), ("original_rear_margin_percent", "r"), ("redesigned_spectral_radius", "r"), ("redesigned_rear_upper", "r"), ("redesigned_rear_margin_percent", "r"), ("baseline_rear_feasible_lower", "r")]
    write_tabular(OUT / "rear_dynamics_sensitivity.tex", rear_cols, rear_rows, long=True, caption="Rear-dynamics discrepancy sensitivity at the archived limiting plant; margins compare proposed rear upper bounds with sampled-LQR feasible witnesses.", label="tab:step2a-rear-dynamics")

    write_json(OUT / "unsprung_gravity_sign_check.json", {"nominal_70kmh_rows": sign_rows, "free_body_check": gravity_rows, "source_equation_note": "The local 2017 PDF prints +m_uF*g*h_u*phi_uF and -m_uR*g*h_u*phi_uR on the right side of Eq. (10). This study tests the latter with the same global positive-roll convention and holds the nominal feedback gain fixed."})
    write_csv(OUT / "unsprung_gravity_sign_check.csv", sign_rows)
    sign_cols = [("gravity_sign_convention", "l"), ("controller", "l"), ("spectral_radius", "r"), ("U_front", "r"), ("U_rear", "r"), ("peak_current_mA", "r"), ("max_non_ltr_utilization", "r"), ("delta_rho_sym_minus_published", "r"), ("delta_U_front_sym_minus_published", "r"), ("delta_U_rear_sym_minus_published", "r")]
    write_tabular(OUT / "unsprung_gravity_sign_check.tex", sign_cols, sign_rows, long=True, caption="Closed-loop sensitivity to the rear unsprung gravity sign; identical nominal gains isolate the plant-equation change.", label="tab:step2a-gravity-sign")
    write_json(OUT / "unsprung_gravity_free_body.json", {"rows": gravity_rows})
    write_csv(OUT / "unsprung_gravity_free_body.csv", gravity_rows)
    free_body_columns = [("positive_roll_perturbation_rad", "r"), ("front_gravity_torque_same_axis_Nm", "r"), ("rear_gravity_torque_same_axis_Nm", "r"), ("rear_source_torque_as_printed_Nm", "r"), ("rear_torque_difference_Nm", "r")]
    write_tabular(OUT / "unsprung_gravity_free_body.tex", free_body_columns, gravity_rows)

    write_json(OUT / "reference_digitization_sensitivity.json", {"protocol": {"seed": 20261208, "perturbations_per_trace": 128, "time_jitter": "independent internal vertex uniform +/- 0.25 of minimum recorded sample interval; endpoints fixed", "ordinate_jitter": "independent uniform +/- 0.5 median adjacent nonzero ordinate step", "interpretation": "finite-coordinate sensitivity diagnostic, not a calibrated pixel uncertainty or confidence interval", "provenance": "validation/data/provenance.json identifies Figure 8 reference polylines as previously extracted from the historical manuscript"}, "rows": digitization_rows})
    write_csv(OUT / "reference_digitization_sensitivity.csv", digitization_rows)
    digit_cols = [("trace", "l"), ("vertex_count", "r"), ("min_sample_spacing_s", "r"), ("median_sample_spacing_s", "r"), ("max_sample_spacing_s", "r"), ("min_nonzero_adjacent_abs_ordinate_step", "r"), ("median_adjacent_abs_ordinate_step", "r"), ("printed_reference_RMS", "r"), ("reconstructed_model_RMS", "r"), ("error_vs_printed_RMS_percent", "r")]
    write_tabular(OUT / "reference_digitization_sensitivity.tex", digit_cols, digitization_rows, long=True, caption="Recorded sample-grid properties and baseline RMS reproduction for the six digitized Figure 8 reference traces.", label="tab:step2a-digitization")
    perturbation_cols = [("trace", "l"), ("perturbation_time_bound_s", "r"), ("perturbation_ordinate_bound", "r"), ("perturbed_reference_RMS_p05", "r"), ("perturbed_reference_RMS_median", "r"), ("perturbed_reference_RMS_p95", "r"), ("perturbed_error_vs_model_p05_percent", "r"), ("perturbed_error_vs_model_p95_percent", "r"), ("perturbations", "r"), ("seed", "r")]
    write_tabular(OUT / "reference_digitization_perturbations.tex", perturbation_cols, digitization_rows, long=True, caption="Bounded digitization-coordinate perturbation results; percentiles are deterministic sensitivity summaries, not confidence limits.", label="tab:step2a-digitization-perturbations")

    save_plot(lact_rows, longitudinal_rows, lateral_rows)

    arm_nominal = min(lact_rows, key=lambda row: abs(row["moment_arm_m"] - 0.50))
    longitudinal_center = next(row for row in longitudinal_rows if row["speed_kmh"] == 70.0 and row["delta_x_m"] == 0.0 and row["controller"] == "fixed_5pct_rear_reserve")
    lateral_max = next(row for row in lateral_rows if row["speed_kmh"] == 70.0 and row["delta_y_m"] == 0.30 and row["controller"] == "fixed_5pct_rear_reserve")
    nominal_rear = next(row for row in rear_rows if row["case"] == "unperturbed")
    sign_nominal = next(row for row in sign_rows if row["gravity_sign_convention"] == "published_rear_minus" and row["controller"] == "selected_5pct_rear_reserve_FIR_20mA")
    sign_sym = next(row for row in sign_rows if row["gravity_sign_convention"] == "symmetrized_rear_plus" and row["controller"] == "selected_5pct_rear_reserve_FIR_20mA")
    digit_rr = next(row for row in digitization_rows if row["trace"] == "passive_Rr")
    summary = [
        "# Step 2-A Summary", "", "Status: **Executed; finite linear-model sensitivity diagnostics only**", "",
        f"- Actuator arm: at 0.50 m the fixed controller has rho={arm_nominal['fixed_rho']:.6f}, U_F={arm_nominal['fixed_U_front']:.6f}, U_R={arm_nominal['fixed_U_rear']:.6f}, peak current={arm_nominal['fixed_peak_current_mA']:.4f} mA, and rear margin={arm_nominal['fixed_rear_margin_percent']:.4f}%; the 9-plant stability screen covers five arm values and two controller policies.",
        f"- Longitudinal payload: at 70 km/h, mu=0.10, hp=1.80 m, dx=0, the fixed controller has U_F={longitudinal_center['U_front']:.6f} and U_R={longitudinal_center['U_rear']:.6f}; the table includes the frozen sampled-LQR baseline and all requested offsets/speeds.",
        f"- Lateral payload: at 70 km/h and dy=0.30 m, fixed-controller static roll={lateral_max['static_body_roll_deg']:.6f} deg, (R_F0,R_R0)=({lateral_max['static_front_LTR']:.6f},{lateral_max['static_rear_LTR']:.6f}), and combined bounds=({lateral_max['combined_front_peak']:.6f},{lateral_max['combined_rear_peak']:.6f}).",
        f"- Rear discrepancy: the unperturbed limiting-point comparison reproduces margins {nominal_rear['original_rear_margin_percent']:.6f}% (original controller) and {nominal_rear['redesigned_rear_margin_percent']:.6f}% (5% redesign); perturbed cases are tabulated for one-at-a-time +/-10% changes and joint corners.",
        f"- Rear gravity sign: for the selected FIR, rho changes from {sign_nominal['spectral_radius']:.8f} to {sign_sym['spectral_radius']:.8f}; U_F changes {sign_nominal['U_front']:.6f} to {sign_sym['U_front']:.6f}, U_R {sign_nominal['U_rear']:.6f} to {sign_sym['U_rear']:.6f}. Same-axis free-body torque at 1 mrad is +{gravity_rows[0]['rear_gravity_torque_same_axis_Nm']:.6f} N m; Eq. (10) prints the opposite rear sign.",
        f"- Passive-rear reference digitization: {digit_rr['vertex_count']} recorded vertices over {digit_rr['time_start_s']:.3f}--{digit_rr['time_end_s']:.3f} s; median interval {digit_rr['median_sample_spacing_s']:.6f} s; bounded perturbation changes the model-vs-printed RMS discrepancy to {digit_rr['perturbed_error_vs_model_p05_percent']:.4f}--{digit_rr['perturbed_error_vs_model_p95_percent']:.4f}% (sensitivity range, not a confidence interval).",
        "- A lateral payload is modeled as a constant roll-moment input M_x=-m_p g Delta-y. Static controller equilibrium and zero-state steering transient are linearly superposed; |R_i0|+U_i is a triangle-inequality bound for this LTI model, not a guarantee for wheel-load clipping or nonlinear asymmetric limits.",
        "- Outputs are saved as JSON/CSV/TeX under `outputs/package2/`; the 600-DPI grayscale figure is `figures/package2_plant_payload_sensitivity.png` with vector PDF companion.",
        "",
    ]
    (OUT / "Step2A_Summary.md").write_text("\n".join(summary), encoding="utf-8")
    print("Step 2-A completed. Outputs:", OUT, flush=True)


if __name__ == "__main__":
    main()