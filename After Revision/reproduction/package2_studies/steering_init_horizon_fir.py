from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_5"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
AFTER = HERE.parents[1]
WORKSPACE = HERE.parents[3]
OUT = AFTER / "outputs" / "package2"
FIGURES = AFTER / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

S2A_PATH = HERE / "plant_payload_sensitivity.py"
SPEC = importlib.util.spec_from_file_location("step2b_step2a_readonly", S2A_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load read-only Step 2-A helpers from {S2A_PATH}")
S2A = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = S2A
SPEC.loader.exec_module(S2A)

V14 = S2A.V14
BASE = S2A.BASE
PARAM = S2A.PARAM
NOMINAL_GAIN = S2A.NOMINAL_GAIN.copy()
FIR_RESERVE_5 = S2A.FIR_RESERVE_5.copy()
I0 = float(S2A.I0)
H = float(BASE.H)
DEFAULT_TAPS = np.asarray(BASE.DELAYS, dtype=int).copy()
OUTPUTS = (0, 1, 2, 3)


@contextmanager
def steering_configuration(amplitude_deg=2.0, rate_deg_s=5.0, taps=None):
    saved = (BASE.AMP, BASE.RATE, BASE.RHO, np.asarray(BASE.DELAYS).copy())
    BASE.AMP = float(np.deg2rad(amplitude_deg))
    BASE.RATE = float(np.deg2rad(rate_deg_s))
    BASE.RHO = BASE.RATE * BASE.H / BASE.AMP
    if taps is not None:
        BASE.DELAYS = np.asarray(taps, dtype=int).copy()
    try:
        yield
    finally:
        BASE.AMP, BASE.RATE, BASE.RHO, BASE.DELAYS = saved


def make_study(speed_kmh=70.0, overrides=None, phases=9, n=None, gain=NOMINAL_GAIN, label=None):
    kwargs = {
        "speed_kmh": float(speed_kmh),
        "overrides": dict(overrides or {}),
        "feedback_gain": None if gain is None else np.asarray(gain, dtype=float),
        "phases": int(phases),
        "label": label or f"{speed_kmh:g} km/h",
    }
    if n is not None:
        kwargs["n"] = int(n)
    return V14.ParametricStudy(**kwargs)


def json_safe(value):
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(name, payload):
    (OUT / name).write_text(
        json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(name, rows):
    if not rows:
        (OUT / name).write_text("\n", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            clean = {}
            for key in fields:
                value = json_safe(row.get(key))
                clean[key] = json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) else value
            writer.writerow(clean)


def format_number(value):
    if value is None:
        return "--"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "--"
        return f"{float(value):.6g}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    return tex_escape(value)


def tex_escape(value):
    text = str(value)
    for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(old, new)
    return text


def write_tex(name, rows, columns, caption, label, long=True):
    aligns = "@{}" + "".join(item[2] for item in columns) + "@{}"
    headers = [item[1] for item in columns]
    row_end = " " + chr(92) * 2
    lines = [r"\scriptsize"]
    if long:
        lines.extend([
            rf"\begin{{longtable}}{{{aligns}}}",
            rf"\caption{{{caption}}}\label{{{label}}}{row_end}",
            r"\toprule", " & ".join(headers) + row_end, r"\midrule",
            r"\endfirsthead", r"\toprule", " & ".join(headers) + row_end,
            r"\midrule", r"\endhead", r"\midrule",
            rf"\multicolumn{{{len(columns)}}}{{r}}{{Continued on next page}}\\",
            r"\endfoot", r"\bottomrule", r"\endlastfoot",
        ])
    else:
        lines.extend([rf"\begin{{tabular}}{{{aligns}}}", r"\toprule", " & ".join(headers) + row_end, r"\midrule"])
    for row in rows:
        vals = [format_number(row.get(item[0])) for item in columns]
        lines.append(" & ".join(vals) + row_end)
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}" if long else r"\end{tabular}")
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_eval(study, fir, evaluation, baseline_evaluation=None):
    upper = np.asarray(evaluation["continuous_upper"], dtype=float)
    index = int(np.argmax(upper[2:]) + 2)
    result = {
        "spectral_radius": float(study.rho_closed),
        "stable": bool(study.rho_closed < 1.0),
        "U_front": float(upper[0]),
        "U_rear": float(upper[1]),
        "front_peak_current_mA": float(upper[2] * I0 * 1000.0),
        "rear_peak_current_mA": float(upper[3] * I0 * 1000.0),
        "peak_current_mA": float(max(upper[2], upper[3]) * I0 * 1000.0),
        "max_non_ltr_utilization": float(np.max(upper[2:])),
        "limiting_output": study.names[index],
        "phase_grid_U_front": float(evaluation["grid_upper"][0]),
        "phase_grid_U_rear": float(evaluation["grid_upper"][1]),
        "intersample_front": float(evaluation["interpolation_correction"][0]),
        "intersample_rear": float(evaluation["interpolation_correction"][1]),
        "phase_count": int(len(evaluation["phase_times"])),
    }
    if baseline_evaluation is not None:
        lower = float(np.max(np.asarray(baseline_evaluation["phase_primal"])[:, 1]))
        result.update({
            "baseline_rear_feasible_lower": lower,
            "rear_margin_absolute": lower - float(upper[1]),
            "rear_margin_percent": 100.0 * (lower - float(upper[1])) / lower if lower > 0 else None,
        })
    return result


def _selectors(study, knot):
    return study._selector(int(knot))


def ay_output_map(study, fir, tau):
    x_basis, u_basis = study._start_maps
    x_map = x_basis[0] + np.einsum("q,qan->an", np.asarray(fir).reshape(-1), x_basis[1:])
    u_map = u_basis[0] + np.einsum("q,qan->an", np.asarray(fir).reshape(-1), u_basis[1:])
    k = study.n - 1
    at, bt, g0, g1 = BASE.foh_zoh_lift(study.A, study.B, study.D, float(tau), study.h)
    x_phase = at @ x_map + bt @ u_map
    x_phase += np.outer(g0 * BASE.AMP, _selectors(study, k))
    x_phase += np.outer(g1 * BASE.AMP, _selectors(study, k + 1))
    lam = float(tau) / study.h
    delta_map = BASE.AMP * ((1.0 - lam) * _selectors(study, k) + lam * _selectors(study, k + 1))
    speed = float(study.speed_kmh) / 3.6
    hx = speed * study.A[0].copy()
    hx[1] += speed
    hu = speed * study.B[0].copy()
    hd = speed * float(study.D[0, 0])
    return hx @ x_phase + hu @ u_map + hd * delta_map


def ay_remainder(study, fir, spacing):
    _, _, vbar = study._intersample_correction(np.asarray(fir).reshape(-1), spacing)
    scale = np.asarray(BASE.STATE_SCALE, dtype=float)
    sinv = np.diag(1.0 / scale)
    s = np.diag(scale)
    j = np.zeros((14, 14))
    j[:10, :10] = sinv @ study.A @ s
    j[:10, 10:12] = sinv @ study.B * I0
    j[:10, 12] = sinv @ study.D[:, 0]
    j[12, 13] = 1.0
    c = np.zeros(14)
    speed = float(study.speed_kmh) / 3.6
    row = speed * study.A[0].copy()
    row[1] += speed
    c[:10] = row * scale
    c[10:12] = speed * study.B[0] * I0
    c[12] = speed * float(study.D[0, 0])
    second = float(np.abs(c @ (j @ j)) @ expm(np.abs(j) * study.h) @ vbar)
    return second * spacing * spacing / 8.0, second


def steady_state_ay(study, fir, steer_deg, phase_count=41):
    w = float(steer_deg) / (np.rad2deg(BASE.AMP))
    f = np.asarray(fir, dtype=float).reshape(2, 6)
    feed = I0 * np.sum(f, axis=1) * w
    delta = BASE.AMP * w
    forcing = study.bd_phys @ feed + (study.g0 + study.g1) * delta
    xss = np.linalg.solve(np.eye(10) - study.ac, forcing)
    current = -study.K @ xss + feed
    speed = float(study.speed_kmh) / 3.6
    vals = []
    for tau in np.linspace(0.0, study.h, int(phase_count)):
        at, bt, g0, g1 = BASE.foh_zoh_lift(study.A, study.B, study.D, float(tau), study.h)
        x = at @ xss + bt @ current + (g0 + g1) * delta
        beta_dot = study.A[0] @ x + study.B[0] @ current + study.D[0, 0] * delta
        vals.append(float(speed * (beta_dot + x[1])))
    idx = int(np.argmax(np.abs(vals)))
    return {"steady_state_peak_abs_m_s2": abs(vals[idx]), "steady_state_signed_m_s2": vals[idx], "steady_state_peak_abs_g": abs(vals[idx]) / 9.81, "equilibrium_state": xss}


def transient_ay_bound(study, fir, phases=41):
    tau_values = np.linspace(0.0, study.h, int(phases))
    values = np.asarray([study.support(ay_output_map(study, fir, tau)) for tau in tau_values])
    correction, second = ay_remainder(study, fir, study.h / (phases - 1))
    maximum = float(np.max(values) + correction)
    return {
        "transient_peak_abs_bound_m_s2": maximum,
        "transient_peak_abs_bound_g": maximum / 9.81,
        "phase_grid_peak_m_s2": float(np.max(values)),
        "intersample_correction_m_s2": float(correction),
        "second_derivative_envelope_m_s4": float(second),
        "phase_count": int(phases),
    }


def steering_ay_study():
    rows = []
    for speed in (50.0, 55.0, 60.0, 65.0, 70.0, 75.0):
        with steering_configuration(2.0, 5.0, DEFAULT_TAPS):
            study = make_study(speed, phases=9, label=f"a_y {speed:g} km/h")
            for controller, fir in (("Sampled LQR baseline", np.zeros((2, 6))), ("Fixed 5% rear-reserve FIR", FIR_RESERVE_5)):
                steady = steady_state_ay(study, fir, 2.0)
                transient = transient_ay_bound(study, fir, phases=41)
                rows.append({
                    "speed_kmh": speed,
                    "controller": controller,
                    "spectral_radius": float(study.rho_closed),
                    "steady_state_peak_abs_m_s2": steady["steady_state_peak_abs_m_s2"],
                    "steady_state_peak_abs_g": steady["steady_state_peak_abs_g"],
                    "transient_peak_abs_bound_m_s2": transient["transient_peak_abs_bound_m_s2"],
                    "transient_peak_abs_bound_g": transient["transient_peak_abs_bound_g"],
                    "phase_grid_peak_m_s2": transient["phase_grid_peak_m_s2"],
                    "intersample_correction_m_s2": transient["intersample_correction_m_s2"],
                })
        print(f"completed lateral-acceleration coverage at {speed:g} km/h", flush=True)
    ratio_rows = []
    for ratio in (18.0, 20.0, 22.0):
        ratio_rows.append({
            "steering_ratio": ratio,
            "steering_wheel_angle_deg": 2.0 * ratio,
            "steering_wheel_rate_deg_s": 5.0 * ratio,
        })
    return rows, ratio_rows


def steering_domain_extensions():
    rows = []
    for amp, rate, label in ((2.0, 5.0, "declared 2deg/5deg_s"), (3.0, 5.0, "amplitude 3deg, rate 5deg_s"), (2.0, 7.5, "amplitude 2deg, rate 7.5deg_s")):
        with steering_configuration(amp, rate, DEFAULT_TAPS):
            proposed = make_study(70.0, phases=9, label=label + ":FIR")
            baseline = make_study(70.0, phases=9, label=label + ":LQR")
            base_eval = baseline.evaluate(np.zeros(12), phases=41)
            for controller, study, fir in (("Sampled LQR baseline", baseline, np.zeros(12)), ("Fixed 5% rear-reserve FIR", proposed, FIR_RESERVE_5.reshape(-1))):
                ev = study.evaluate(fir, phases=41)
                row = summarize_eval(study, fir, ev, base_eval if controller.startswith("Fixed") else None)
                limit_index = int(np.argmax(np.asarray(ev["continuous_upper"])[2:]) + 2)
                row.update({
                    "domain": label,
                    "delta_max_deg": amp,
                    "delta_rate_max_deg_s": rate,
                    "eta_normalized_increment": rate * BASE.H / amp,
                    "controller": controller,
                    "limiting_output": study.names[limit_index],
                    "current_cap_exceeded": bool(row["peak_current_mA"] > 20.0),
                    "any_non_ltr_guard_exceeded": bool(row["max_non_ltr_utilization"] > 1.0),
                })
                rows.append(row)
        print(f"completed steering-domain case {label}", flush=True)
    return rows


def witness_summary(study, evaluation, fir, baseline_evaluation, amp_deg, rate_deg_s):
    index = int(np.argmax(evaluation["phase_upper"][:, 1]))
    tau = float(evaluation["phase_times"][index])
    witness = np.asarray(evaluation["witnesses"][index][1], dtype=float)
    maps = study.maps([tau])
    g_prop = study.combine_maps(maps, np.asarray(fir).reshape(-1))[0, 1]
    g_base = study.combine_maps(maps, np.zeros(12))[0, 1]
    proposed_value = float(g_prop @ witness)
    baseline_value = float(g_base @ witness)
    steering = amp_deg * witness
    rates = np.diff(np.r_[0.0, steering]) / study.h
    physical_rate_steps = np.diff(steering)
    nonzero_rate_steps = physical_rate_steps[np.abs(physical_rate_steps) > 1e-9]
    baseline_lower = float(np.max(np.asarray(baseline_evaluation["phase_primal"])[:, 1]))
    metrics = summarize_eval(study, fir, evaluation, baseline_evaluation)
    return {
        "amplitude_deg": amp_deg,
        "rate_limit_deg_s": rate_deg_s,
        "eta": rate_deg_s * study.h / amp_deg,
        "rho": float(study.rho_closed),
        "U_front": metrics["U_front"],
        "U_rear": metrics["U_rear"],
        "sampled_LQR_rear_feasible_lower": baseline_lower,
        "one_sided_rear_margin": baseline_lower - metrics["U_rear"],
        "one_sided_rear_margin_percent": metrics["rear_margin_percent"],
        "winning_phase_s": tau,
        "winning_phase_index_of_81": index,
        "FIR_rear_at_its_witness": proposed_value,
        "sampled_LQR_rear_on_same_FIR_witness": baseline_value,
        "rear_feedforward_overexcitation_abs": abs(proposed_value) - abs(baseline_value),
        "rear_feedforward_overexcitation_percent": 100.0 * (abs(proposed_value) - abs(baseline_value)) / abs(baseline_value) if baseline_value else None,
        "witness_max_abs_normalized_knot": float(np.max(np.abs(witness))),
        "witness_max_abs_step_normalized": float(np.max(np.abs(np.diff(np.r_[0.0, witness])))),
        "witness_max_abs_steering_rate_deg_s": float(np.max(np.abs(rates))),
        "witness_rate_sign_transitions": int(np.count_nonzero(np.diff(np.sign(nonzero_rate_steps)) != 0)),
        "witness_normalized_knots": witness.tolist(),
        "witness_road_wheel_knots_deg": steering.tolist(),
        "witness_road_wheel_rates_deg_s": rates.tolist(),
    }


def narrow_amplitude_witness_study():
    rows = []
    for amp in (1.0, 2.0):
        with steering_configuration(amp, 5.0, DEFAULT_TAPS):
            proposed = make_study(75.0, S2A.V14.distributed_payload_overrides(0.05, 1.475), phases=9, label=f"witness {amp:g}deg fixed FIR")
            baseline = make_study(75.0, S2A.V14.distributed_payload_overrides(0.05, 1.475), phases=9, label=f"witness {amp:g}deg sampled LQR")
            ev_prop = proposed.evaluate(FIR_RESERVE_5.reshape(-1), phases=81)
            ev_base = baseline.evaluate(np.zeros(12), phases=81)
            rows.append(witness_summary(proposed, ev_prop, FIR_RESERVE_5, ev_base, amp, 5.0))
        print(f"completed exact 81-phase rear witness for {amp:g} degree family", flush=True)
    return rows


def initial_state_equilibria(study):
    result = {}
    for steer in (0.5, 1.0):
        delta = float(np.deg2rad(steer))
        forcing = (study.g0 + study.g1) * delta
        xss = np.linalg.solve(np.eye(10) - study.ac, forcing)
        result[f"cornering_{steer:g}deg"] = {"steer_deg": steer, "x0": xss}
    return result


def initial_state_response_study():
    with steering_configuration(2.0, 5.0, DEFAULT_TAPS):
        study = make_study(70.0, phases=9, label="nonzero initial state nominal")
        n = study.n
        phase_values = np.linspace(0.0, study.h, 5)
        x0_box = np.zeros(10)
        x0_box[2] = np.deg2rad(0.5)
        pmax = 120000.0 / float(PARAM.area)
        x0_box[6] = 0.10 * pmax
        x0_box[8] = 0.10 * pmax
        equilibria = initial_state_equilibria(study)
        x0_scenarios = {"zero_initial_state": np.zeros(10), **{name: np.asarray(row["x0"], dtype=float) for name, row in equilibria.items()}, "symmetric_initial_state_box": x0_box.copy()}
        # Evaluate the affine support and every initial-state offset at the same time/phase points.
        supports = np.zeros((n, len(phase_values), len(OUTPUTS)))
        offsets = {name: np.zeros_like(supports) for name in x0_scenarios}
        box_offsets = np.zeros_like(supports)
        state_map = np.zeros((10, n))
        state_transition = study.ac.copy()
        powers = np.eye(10)
        f = FIR_RESERVE_5.reshape(-1)
        for k in range(n):
            feed = np.zeros((2, n))
            for channel in range(2):
                for tap_index, delay in enumerate(DEFAULT_TAPS):
                    feed[channel] += f[channel * 6 + tap_index] * _selector(study, k - int(delay))
            current_map = -study.K @ state_map + I0 * feed
            sel0 = _selector(study, k)
            sel1 = _selector(study, k + 1)
            for qi, tau in enumerate(phase_values):
                at, bt, g0, g1 = BASE.foh_zoh_lift(study.A, study.B, study.D, float(tau), study.h)
                x_phase = at @ state_map + bt @ current_map
                x_phase += np.outer(g0 * BASE.AMP, sel0) + np.outer(g1 * BASE.AMP, sel1)
                lam = float(tau) / study.h
                delta_map = BASE.AMP * ((1.0 - lam) * sel0 + lam * sel1)
                ymap = study.C @ x_phase + study.Du @ current_map + np.outer(study.Ddelta, delta_map)
                phi = (at - bt @ study.K) @ powers
                yfree = study.C @ phi - study.Du @ study.K @ powers
                for oi, output in enumerate(OUTPUTS):
                    sigma = float(study.support(ymap[output]))
                    supports[k, qi, oi] = sigma
                    for name, x0 in x0_scenarios.items():
                        offsets[name][k, qi, oi] = abs(float(yfree[output] @ x0))
                    box_offsets[k, qi, oi] = float(np.abs(yfree[output]) @ x0_box)
            state_map = study.ad @ state_map + study.bd_phys @ current_map
            state_map += np.outer(study.g0 * BASE.AMP, sel0) + np.outer(study.g1 * BASE.AMP, sel1)
            powers = state_transition @ powers
            if (k + 1) % 50 == 0:
                print(f"nonzero-initial affine maps {k + 1}/{n}", flush=True)
        # Bound intersample excursions with the exact second-derivative envelope, augmented by free-response envelopes.
        zero_correction, second_zero, base_vbar = study._intersample_correction(f, study.h / (len(phase_values) - 1))
        scale = np.asarray(BASE.STATE_SCALE, dtype=float)
        z = np.zeros((14, 14))
        sinv = np.diag(1.0 / scale)
        s = np.diag(scale)
        z[:10, :10] = sinv @ study.A @ s
        z[:10, 10:12] = sinv @ study.B * I0
        z[:10, 12] = sinv @ study.D[:, 0]
        z[12, 13] = 1.0
        caug = np.zeros((16, 14))
        caug[:, :10] = study.C @ s
        caug[:, 10:12] = study.Du * I0
        caug[:, 12] = study.Ddelta
        exp_bound = expm(np.abs(z) * study.h)
        transition_powers = [np.eye(10)]
        for _ in range(n):
            transition_powers.append(study.ac @ transition_powers[-1])
        scenario_rows = []
        cornering_meta = {}
        for name, row in equilibria.items():
            x0 = np.asarray(row["x0"], dtype=float)
            cornering_meta[name] = {"steer_deg": row["steer_deg"], "x0": x0.tolist(), "beta_deg": float(np.rad2deg(x0[0])), "yaw_rate_rad_s": float(x0[1]), "body_roll_deg": float(np.rad2deg(x0[2])), "roll_rate_rad_s": float(x0[3])}
        for name, x0 in x0_scenarios.items():
            xbound = x0_box if name == "symmetric_initial_state_box" else np.abs(x0)
            affine_offsets = box_offsets if name == "symmetric_initial_state_box" else offsets[name]
            extra_x = np.zeros(10)
            extra_u = np.zeros(2)
            for power in transition_powers:
                extra_x = np.maximum(extra_x, np.abs(power) @ xbound)
                extra_u = np.maximum(extra_u, np.abs(study.K @ power) @ xbound / I0)
            vbar = base_vbar.copy()
            vbar[:10] += extra_x / scale
            vbar[10:12] += extra_u
            second = np.abs(caug @ (z @ z)) @ exp_bound @ vbar
            correction = second * (study.h / (len(phase_values) - 1)) ** 2 / 8.0
            for oi, output in enumerate(OUTPUTS):
                grid = supports[:, :, oi] + (box_offsets[:, :, oi] if name == "symmetric_initial_state_box" else offsets[name][:, :, oi])
                peak_grid = float(np.max(grid))
                peak = peak_grid + float(correction[output])
                base_grid = float(np.max(supports[:, :, oi]))
                affine_peak = float(np.max(affine_offsets[:, :, oi]))
                scenario_rows.append({
                    "scenario": name,
                    "output": study.names[output],
                    "peak_bound": peak,
                    "peak_bound_mA": peak * I0 * 1000.0 if "current" in study.names[output] else None,
                    "zero_initial_same_mesh_bound": base_grid + float(zero_correction[output]),
                    "increment_from_initial_state": peak - (base_grid + float(zero_correction[output])),
                    "max_affine_initial_state_term": affine_peak,
                    "max_affine_initial_state_term_mA": affine_peak * I0 * 1000.0 if "current" in study.names[output] else None,
                    "phase_grid_peak": peak_grid,
                    "intersample_correction": float(correction[output]),
                    "phase_count_per_hold": len(phase_values),
                    "horizon_s": float(n * study.h),
                    "initial_state_box_phi_rad": float(x0_box[2]),
                    "initial_state_box_pressure_Pa": float(x0_box[6]),
                    "pressure_max_assumption_Pa": float(pmax),
                    "rho": float(study.rho_closed),
                })
        ev41 = study.evaluate(f, phases=41)
        zero_41 = {"U_front": float(ev41["continuous_upper"][0]), "U_rear": float(ev41["continuous_upper"][1]), "peak_current_mA": float(max(ev41["continuous_upper"][2:4]) * I0 * 1000), "max_non_ltr_utilization": float(np.max(ev41["continuous_upper"][2:]))}
    return {"rows": scenario_rows, "cornering_initial_states": cornering_meta, "zero_initial_41phase_reference": zero_41,
            "method": "For each hold interval and five phases, exact LP support of steering plus the exact free-state affine term; symmetric box adds sum_j |(C_a Phi)_j| xbar_j. A componentwise matrix-exponential second-derivative envelope bounds the 5-ms phase-grid gap. Current bounds and affine current terms are also reported in mA.",
            "initial_state_box": {"phi_body_abs_rad": float(x0_box[2]), "pressure_abs_Pa_each": float(x0_box[6]), "pressure_max_Pa": float(pmax), "other_state_components": "zero"},
            "cornering_state_convention": "Exact sampled closed-loop equilibrium under constant steering and sampled-LQR baseline, with steering-force hold lift; subsequent declared transient is superposed as an independent zero-origin steering perturbation and FIR delay history is initialized to zero."}


def _selector(study, knot):
    return study._selector(int(knot))


def evaluate_selected(study, fir, outputs=(0, 1, 2, 3), phases=9):
    phase_times = np.linspace(0.0, study.h, int(phases))
    maps = study.maps(phase_times)
    g = study.combine_maps(maps, np.asarray(fir, dtype=float).reshape(-1))
    upper = np.zeros((len(phase_times), 16))
    primal = np.zeros_like(upper)
    corrections = np.zeros_like(upper)
    for qi in range(len(phase_times)):
        for output in outputs:
            up, _, feasible, correction = study.support(g[qi, output], return_witness=True)
            upper[qi, output] = up
            primal[qi, output] = feasible
            corrections[qi, output] = correction
    interpolation, second, vbar = study._intersample_correction(np.asarray(fir).reshape(-1), study.h / (int(phases) - 1))
    return {"phase_times": phase_times, "phase_upper": upper, "phase_primal": primal,
            "grid_upper": np.max(upper, axis=0), "interpolation_correction": interpolation,
            "continuous_upper": np.max(upper, axis=0) + interpolation,
            "support_corrections": corrections, "second_derivative_bound": second,
            "interval_start_bound": vbar, "evaluated_outputs": list(outputs)}


def long_horizon_study():
    rows = []
    horizons = (4, 8, 12, 16, 20)
    nominal_area = float(PARAM.area)
    payload = V14.distributed_payload_overrides(0.10, 1.80)
    nominal_case = {**payload, "area": nominal_area}
    reduced_case = {**payload, "area": 0.8 * nominal_area}
    cases = (("nominal_Ap", nominal_case, 0.901), ("near_marginal_Ap_0p8", reduced_case, 0.999))
    for case_name, overrides, expected_rho in cases:
        for horizon in horizons:
            n = int(round(horizon / H))
            with steering_configuration(2.0, 5.0, DEFAULT_TAPS):
                study = make_study(50.0, overrides, phases=9, n=n, label=f"{case_name} 50kmh high-payload {horizon}s")
                ev = evaluate_selected(study, FIR_RESERVE_5.reshape(-1), outputs=OUTPUTS, phases=9)
                upper = np.asarray(ev["continuous_upper"], dtype=float)
                row = {
                    "spectral_radius": float(study.rho_closed),
                    "U_front": float(upper[0]),
                    "U_rear": float(upper[1]),
                    "front_peak_current_mA": float(upper[2] * I0 * 1000.0),
                    "rear_peak_current_mA": float(upper[3] * I0 * 1000.0),
                    "peak_current_mA": float(max(upper[2], upper[3]) * I0 * 1000.0),
                    "phase_count": int(len(ev["phase_times"])),
                    "plant_case": case_name,
                    "horizon_s": horizon,
                    "hold_intervals": n,
                    "expected_rho_reference": expected_rho,
                    "settling_time_1e_s": float(-study.h / np.log(study.rho_closed)),
                    "settling_time_2percent_s": float(study.h * np.log(0.02) / np.log(study.rho_closed)),
                    "speed_kmh": 50.0,
                    "payload_mass_fraction": 0.10,
                    "payload_height_m": 1.80,
                    "area_ratio": float(overrides.get("area", nominal_area) / nominal_area),
                    "relative_front_growth_vs_4s_percent": None,
                    "relative_rear_growth_vs_4s_percent": None,
                }
                rows.append(row)
            print(f"completed {case_name}, horizon {horizon}s; rho={row['spectral_radius']:.9f}", flush=True)
    for case_name, _, _ in cases:
        group = [r for r in rows if r["plant_case"] == case_name]
        first = next(r for r in group if r["horizon_s"] == 4)
        for row in group:
            row["relative_front_growth_vs_4s_percent"] = 100.0 * (row["U_front"] - first["U_front"]) / first["U_front"]
            row["relative_rear_growth_vs_4s_percent"] = 100.0 * (row["U_rear"] - first["U_rear"]) / first["U_rear"]
    return rows


def repeated_lane_change():
    n = int(round(12.0 / H))
    one = np.zeros(201)
    for k in range(1, 201):
        if k <= 20:
            one[k] = k / 20.0
        elif k <= 70:
            one[k] = 1.0
        elif k <= 110:
            one[k] = 1.0 - (k - 70) / 20.0
        elif k <= 160:
            one[k] = -1.0
        elif k <= 180:
            one[k] = -1.0 + (k - 160) / 20.0
        else:
            one[k] = 0.0
    wfull = np.r_[0.0, np.tile(one[1:], 3)]
    if len(wfull) != n + 1:
        raise AssertionError("repeated maneuver knot count mismatch")
    with steering_configuration(2.0, 5.0, DEFAULT_TAPS):
        rows = []
        for controller, fir in (("Sampled LQR baseline", np.zeros((2, 6))), ("Fixed 5% rear-reserve FIR", FIR_RESERVE_5)):
            study = make_study(70.0, phases=9, n=n, label=f"12s repeated maneuver {controller}")
            data = simulate_fine(study, fir, wfull, refine=4)
            y = data["outputs"]
            rows.append({
                "controller": controller,
                "horizon_s": 12.0,
                "steering_cycles": 3,
                "max_abs_steering_deg": float(np.max(np.abs(data["steering_deg"]))),
                "max_abs_steering_rate_deg_s": float(np.max(np.abs(np.diff(np.r_[0.0, data["steering_deg"]]) / (H / 4)))),
                "front_LTR_peak": float(np.max(np.abs(y[:, 0]))),
                "rear_LTR_peak": float(np.max(np.abs(y[:, 1]))),
                "front_peak_current_mA": float(np.max(np.abs(y[:, 2])) * I0 * 1000),
                "rear_peak_current_mA": float(np.max(np.abs(y[:, 3])) * I0 * 1000),
                "max_non_ltr_utilization": float(np.max(np.abs(y[:, 2:]))),
                "sample_substep_ms": H * 1000 / 4,
                "note": "trajectory replay, not a support-LP family bound",
            })
    return {"sequence_knots_normalized": wfull.tolist(), "rows": rows}


def simulate_fine(study, fir, wfull, refine=4):
    f = np.asarray(fir, dtype=float).reshape(2, 6)
    x = np.zeros(10)
    times, states, currents, steering, outputs = [], [], [], [], []
    lifts = [BASE.foh_zoh_lift(study.A, study.B, study.D, q * study.h / refine, study.h) for q in range(refine)]
    for k in range(study.n):
        feed = np.zeros(2)
        for channel in range(2):
            for j, delay in enumerate(DEFAULT_TAPS):
                idx = k - int(delay)
                if idx >= 0:
                    feed[channel] += f[channel, j] * wfull[idx]
        u = -study.K @ x + I0 * feed
        for q, (at, bt, g0, g1) in enumerate(lifts):
            lam = (q / refine)
            delta = BASE.AMP * ((1.0 - lam) * wfull[k] + lam * wfull[k + 1])
            xp = at @ x + bt @ u + g0 * BASE.AMP * wfull[k] + g1 * BASE.AMP * wfull[k + 1]
            yy = study.C @ xp + study.Du @ u + study.Ddelta * delta
            times.append(k * study.h + q * study.h / refine)
            states.append(xp.copy())
            currents.append(u.copy())
            steering.append(delta)
            outputs.append(yy)
        x = study.ad @ x + study.bd_phys @ u + study.g0 * BASE.AMP * wfull[k] + study.g1 * BASE.AMP * wfull[k + 1]
    return {"times_s": np.asarray(times), "states": np.asarray(states), "currents_A": np.asarray(currents), "steering_deg": np.rad2deg(np.asarray(steering)), "outputs": np.asarray(outputs)}


def alternative_tap_study():
    tap_sets = {
        "baseline_log_multiscale": [0, 2, 5, 10, 20, 40],
        "uniform_short": [0, 2, 4, 6, 8, 10],
        "uniform_medium": [0, 4, 8, 12, 16, 20],
        "uniform_long": [0, 8, 16, 24, 32, 40],
    }
    rows = []
    coefficients = {}
    for name, taps in tap_sets.items():
        with steering_configuration(2.0, 5.0, taps):
            study = make_study(70.0, phases=9, label=f"tap bank {name}")
            zero_eval = study.evaluate(np.zeros(12), phases=41)
            baseline_lower = float(np.max(zero_eval["phase_primal"][:, 1]))
            baseline_grid = float(zero_eval["grid_upper"][1])
            caps = V14.v4.v3.base_caps([study], current_caps=[0.985, 0.985], other_margin=0.980)
            rear_guard = 0.05 * baseline_lower
            caps[0, 1] = baseline_grid - rear_guard
            designer = V14.v4.v3.RobustDesigner([study], objective_outputs=(0,), caps=caps)
            candidates = [np.zeros(12), FIR_RESERVE_5.reshape(-1)]
            start = time.perf_counter()
            result = designer.synthesize(candidates, tolerance=7e-6, max_iterations=180, verbose=True)
            elapsed = time.perf_counter() - start
            ev = study.evaluate(result.f, phases=41)
            row = summarize_eval(study, result.f, ev, zero_eval)
            row.update({
                "tap_distribution": name,
                "delays_samples": list(map(int, taps)),
                "delays_s": [float(v * H) for v in taps],
                "six_tap_locations": 6,
                "coefficient_count_two_channels": 12,
                "synthesis_status": "ok",
                "exchange_iterations": len(result.history),
                "exchange_scenarios": len(result.scenarios),
                "synthesis_runtime_s": elapsed,
                "design_gamma": float(result.gamma),
                "rear_grid_cap": float(caps[0, 1]),
                "rear_design_guard": float(rear_guard),
                "baseline_rear_feasible_lower": baseline_lower,
                "baseline_rear_phase_grid_upper": baseline_grid,
                "max_non_ltr_utilization": float(np.max(ev["continuous_upper"][2:])),
                "verified_rear_margin_percent": float(100.0 * (baseline_lower - ev["continuous_upper"][1]) / baseline_lower),
            })
            rows.append(row)
            coefficients[name] = np.asarray(result.f, dtype=float).reshape(2, 6).tolist()
            write_json("fir_tap_distributions_partial.json", {"rows": rows, "coefficients": coefficients})
            print(f"completed FIR distribution {name}: front={row['U_front']:.6f}, rear={row['U_rear']:.6f}", flush=True)
    return {"rows": rows, "coefficients": coefficients, "protocol": {
        "nominal_speed_kmh": 70.0, "amplitude_deg": 2.0, "rate_deg_s": 5.0,
        "authority_mA_per_channel": 20.0, "objective": "minimize front LTR upper bound",
        "rear_protection": "grid support cap = sampled-LQR feasible rear lower minus 5% of that lower",
        "other_output_caps": "0.980 normalized; current caps 0.985 normalized, with 20 mA reference current",
        "solver": "existing finite-scenario exchange LP (SciPy HiGHS)",
        "screen_phases": 9, "verification_phases": 41,
        "six_locations_yield_12_coefficients": True,
    }}


def save_figure(horizon_rows, fir_rows):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), constrained_layout=True)
    styles = {"nominal_Ap": ("-", "o", "0.05"), "near_marginal_Ap_0p8": ("--", "s", "0.45")}
    for case in ("nominal_Ap", "near_marginal_Ap_0p8"):
        group = [row for row in horizon_rows if row["plant_case"] == case]
        ls, marker, color = styles[case]
        axes[0].plot([r["horizon_s"] for r in group], [max(r["U_front"], r["U_rear"]) for r in group], ls=ls, marker=marker, color=color, label=("Nominal $A_p$" if case == "nominal_Ap" else r"Near-marginal $0.8 A_p$"))
    axes[0].set_xlabel("Horizon (s)")
    axes[0].set_ylabel("Worst axle LTR upper bound")
    axes[0].grid(True, color="0.85", linewidth=0.6)
    axes[0].legend(frameon=False)
    labels = [row["tap_distribution"].replace("_", "\n") for row in fir_rows]
    x = np.arange(len(fir_rows))
    width = 0.34
    axes[1].bar(x - width / 2, [r["U_front"] for r in fir_rows], width, color="0.15", edgecolor="black", hatch="///", label="Front LTR")
    axes[1].bar(x + width / 2, [r["U_rear"] for r in fir_rows], width, color="0.70", edgecolor="black", hatch="...", label="Rear LTR")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("LTR upper bound")
    axes[1].grid(axis="y", color="0.85", linewidth=0.6)
    axes[1].legend(frameon=False)
    fig.savefig(FIGURES / "package2b_init_horizon_fir.png", dpi=600, facecolor="white")
    fig.savefig(FIGURES / "package2b_init_horizon_fir.pdf", facecolor="white")
    plt.close(fig)


def main():
    start_all = time.perf_counter()
    ay_rows, ratio_rows = steering_ay_study()
    write_json("steering_ay_coverage.json", {"rows": ay_rows, "steering_ratio_examples": ratio_rows, "protocol": {"delta_max_deg": 2.0, "delta_rate_max_deg_s": 5.0, "speed_kmh": [50.0, 55.0, 60.0, 65.0, 70.0, 75.0], "controller_gain": "frozen nominal sampled-LQR gain", "transient_method": "41 phase support LP plus matrix-exponential intersample remainder", "ay_definition": "v*(beta_dot + yaw_rate)"}})
    write_csv("steering_ay_coverage.csv", ay_rows)
    write_tex("steering_ay_coverage.tex", ay_rows, [("speed_kmh", r"$v$ (km/h)", "r"), ("controller", "Controller", "l"), ("steady_state_peak_abs_m_s2", r"Steady $|a_y|$ (m/s$^2$)", "r"), ("steady_state_peak_abs_g", r"Steady $|a_y|$ ($g$)", "r"), ("transient_peak_abs_bound_m_s2", r"Transient $|a_y|$ bound (m/s$^2$)", "r"), ("transient_peak_abs_bound_g", r"Transient $|a_y|$ bound ($g$)", "r")], "Steady and peak transient lateral acceleration over the declared steering polytope.", "tab:step2b-ay")
    write_json("steering_wheel_ratio_examples.json", {"rows": ratio_rows, "road_wheel_angle_deg": 2.0, "road_wheel_rate_deg_s": 5.0, "interpretation": "steering-wheel values use direct multiplication by steering ratio"})
    write_csv("steering_wheel_ratio_examples.csv", ratio_rows)
    write_tex("steering_wheel_ratio_examples.tex", ratio_rows, [("steering_ratio", "Steering ratio", "r"), ("steering_wheel_angle_deg", "Wheel angle (deg)", "r"), ("steering_wheel_rate_deg_s", "Wheel rate (deg/s)", "r")], "Illustrative steering-wheel equivalents for the declared road-wheel family.", "tab:step2b-steering-ratio", long=False)

    extension_rows = steering_domain_extensions()
    write_json("steering_domain_extensions.json", {"rows": extension_rows, "linear_scaling_note": "Linear responses scale with absolute steering only when normalized knot geometry is unchanged; changing amplitude or rate also changes eta and therefore the feasible signal shapes."})
    write_csv("steering_domain_extensions.csv", extension_rows)
    write_tex("steering_domain_extensions.tex", extension_rows, [("domain", "Steering family", "l"), ("controller", "Controller", "l"), ("eta_normalized_increment", r"$\eta$", "r"), ("U_front", r"$U_F$", "r"), ("U_rear", r"$U_R$", "r"), ("peak_current_mA", r"$I_{\max}$ (mA)", "r"), ("max_non_ltr_utilization", "Max utilization", "r"), ("limiting_output", "Limiting normalized output", "l")], "Effect of expanding road-wheel amplitude or rate limits at the nominal plant.", "tab:step2b-domain")

    witness_rows = narrow_amplitude_witness_study()
    write_json("narrow_amplitude_witnesses.json", {"rows": witness_rows, "limiting_plant": {"speed_kmh": 75.0, "payload_fraction": 0.05, "payload_height_m": 1.475}, "protocol": "81-phase exact support LP; full maximizing normalized steering-knot vectors stored per amplitude; same FIR witness replayed through sampled-LQR baseline"})
    write_csv("narrow_amplitude_witnesses.csv", witness_rows)
    write_tex("narrow_amplitude_witnesses.tex", witness_rows, [("amplitude_deg", r"$\delta_{\max}$ (deg)", "r"), ("eta", r"$\eta$", "r"), ("U_rear", r"$U_R$ FIR", "r"), ("sampled_LQR_rear_feasible_lower", r"Baseline rear lower", "r"), ("one_sided_rear_margin_percent", r"Rear margin (\%)", "r"), ("FIR_rear_at_its_witness", "FIR rear at witness", "r"), ("sampled_LQR_rear_on_same_FIR_witness", "LQR rear, same witness", "r"), ("rear_feedforward_overexcitation_percent", r"Relative FIR increase (\%)", "r")], "Rear-worst 81-phase support witnesses for 1-degree and 2-degree steering families at the limiting payload plant.", "tab:step2b-narrow-witness")

    initial = initial_state_response_study()
    write_json("nonzero_initial_state_bounds.json", initial)
    write_csv("nonzero_initial_state_bounds.csv", initial["rows"])
    write_tex("nonzero_initial_state_bounds.tex", initial["rows"], [("scenario", "Initial condition", "l"), ("output", "Output", "l"), ("peak_bound", "Peak bound", "r"), ("peak_bound_mA", "Peak current (mA)", "r"), ("max_affine_initial_state_term", "Affine term", "r"), ("max_affine_initial_state_term_mA", "Affine current term (mA)", "r"), ("increment_from_initial_state", "Total increment", "r"), ("intersample_correction", "Intersample term", "r")], "Affine finite-horizon support bounds with exact initial-state free response and symmetric-box support term.", "tab:step2b-initial")

    horizons = long_horizon_study()
    write_json("long_horizon_20s.json", {"rows": horizons, "protocol": {"horizons_s": [4, 8, 12, 16, 20], "hold_s": H, "nominal_gain_and_fir_frozen": True, "operating_point": "50 km/h, 10% added mass at 1.80 m payload height", "near_marginal_override": "A_p=0.8 times nominal area", "phases_per_hold": 9, "method": "terminal interval support LP with exact zero-prepending time-shift argument and matrix-exponential intersample correction"}})
    write_csv("long_horizon_20s.csv", horizons)
    write_tex("long_horizon_20s.tex", horizons, [("plant_case", "Plant", "l"), ("horizon_s", "Horizon (s)", "r"), ("spectral_radius", r"$\rho$", "r"), ("settling_time_1e_s", r"$\tau_{1/e}$ (s)", "r"), ("U_front", r"$U_F$", "r"), ("U_rear", r"$U_R$", "r"), ("peak_current_mA", r"$I_{\max}$ (mA)", "r"), ("relative_front_growth_vs_4s_percent", r"Front growth vs 4 s (\%)", "r"), ("relative_rear_growth_vs_4s_percent", r"Rear growth vs 4 s (\%)", "r")], "Horizon truncation screen on nominal and reduced-piston-area plants.", "tab:step2b-horizon")

    repeated = repeated_lane_change()
    write_json("repeated_maneuver_12s.json", repeated)
    write_csv("repeated_maneuver_12s.csv", repeated["rows"])
    write_tex("repeated_maneuver_12s.tex", repeated["rows"], [("controller", "Controller", "l"), ("horizon_s", "Horizon (s)", "r"), ("steering_cycles", "Cycles", "r"), ("front_LTR_peak", r"Peak $|R_F|$", "r"), ("rear_LTR_peak", r"Peak $|R_R|$", "r"), ("front_peak_current_mA", r"Peak $|u_F|$ (mA)", "r"), ("rear_peak_current_mA", r"Peak $|u_R|$ (mA)", "r"), ("max_non_ltr_utilization", "Max utilization", "r")], "Twelve-second repeated lane-change/reversal trajectory replay (diagnostic, not a family support bound).", "tab:step2b-repeated")

    fir_data = alternative_tap_study()
    write_json("fir_tap_distributions.json", fir_data)
    write_csv("fir_tap_distributions.csv", fir_data["rows"])
    write_tex("fir_tap_distributions.tex", fir_data["rows"], [("tap_distribution", "Tap distribution", "l"), ("delays_samples", "Delays (samples)", "l"), ("U_front", r"$U_F$", "r"), ("U_rear", r"$U_R$", "r"), ("verified_rear_margin_percent", r"Rear margin (\%)", "r"), ("max_non_ltr_utilization", "Max utilization", "r"), ("exchange_iterations", "LP iterations", "r")], "Alternative six-location, two-channel FIR tap distributions; exchange synthesis followed by 41-phase verification.", "tab:step2b-taps")

    save_figure(horizons, fir_data["rows"])
    # Preserve the selected metrics as a compact human-readable handoff.
    near = [r for r in horizons if r["plant_case"] == "near_marginal_Ap_0p8"]
    nom = [r for r in horizons if r["plant_case"] == "nominal_Ap"]
    witness_by_amp = {row["amplitude_deg"]: row for row in witness_rows}
    initial_by_case = {(row["scenario"], row["output"]): row for row in initial["rows"]}
    ay_by_controller = {}
    for controller in {row["controller"] for row in ay_rows}:
        selected = [row for row in ay_rows if row["controller"] == controller]
        ay_by_controller[controller] = (min(row["transient_peak_abs_bound_m_s2"] for row in selected), max(row["transient_peak_abs_bound_m_s2"] for row in selected))
    zero_ref = initial["zero_initial_41phase_reference"]
    box_current = max(initial_by_case[("symmetric_initial_state_box", output)]["peak_bound_mA"] for output in ("front_current", "rear_current"))
    summary = [
        "# Step 2-B Summary", "", "Status: Executed finite linear-model diagnostics; no continuous-parameter, nonlinear, or hardware guarantee is claimed.", "",
        f"- Steering family: 18:1--22:1 steering ratios map 2 deg and 5 deg/s to 36--44 deg and 90--110 deg/s. Transient acceleration bounds over 50--75 km/h are {ay_by_controller['Sampled LQR baseline'][0]:.4f}--{ay_by_controller['Sampled LQR baseline'][1]:.4f} m/s^2 for sampled LQR and {ay_by_controller['Fixed 5% rear-reserve FIR'][0]:.4f}--{ay_by_controller['Fixed 5% rear-reserve FIR'][1]:.4f} m/s^2 for fixed FIR.",
        f"- Narrow-amplitude witness: eta is {5.0*H/2.0:.4f} at 2 deg and {5.0*H/1.0:.4f} at 1 deg. The 1-deg FIR rear bound is {witness_by_amp[1.0]['U_rear']:.6f} against baseline lower witness {witness_by_amp[1.0]['sampled_LQR_rear_feasible_lower']:.6f} (margin {witness_by_amp[1.0]['one_sided_rear_margin_percent']:.2f}%). Full knot vectors are archived in narrow_amplitude_witnesses.json.",
        f"- Initial states: the 41-phase zero-state reference is U_F={zero_ref['U_front']:.6f}, U_R={zero_ref['U_rear']:.6f}, Imax={zero_ref['peak_current_mA']:.3f} mA. The 0.5/1-deg cornering and symmetric roll/pressure-box cases are in nonzero_initial_state_bounds.json; maximum box current is {box_current:.3f} mA. Affine terms and peak current in mA are both recorded per output.",
        f"- Long horizons: near-marginal A_p=0.8 rho={near[0]['spectral_radius']:.9f}, 4-s front/rear=({near[0]['U_front']:.6f},{near[0]['U_rear']:.6f}), 20-s=({near[-1]['U_front']:.6f},{near[-1]['U_rear']:.6f}); nominal-area rho={nom[0]['spectral_radius']:.9f} and bounds are effectively unchanged from 4 to 20 s.",
        "- Alternative FIR distributions: six locations per channel yield 12 coefficients; every bank is re-synthesized and checked at 41 phases. The archived FIR-order sensitivity remains direct truncation without retuning; full outputs are in fir_tap_distributions.csv/tex/json.",
        "- A 12-s three-cycle maneuver replay and expanded-domain checks are included as trajectory diagnostics in repeated_maneuver_12s.csv and steering_domain_extensions.csv.",
        "- Clean PDF compilation, citation/reference checks and baseline hashes are verified separately after artifact generation.",
        "",
        f"Total computation elapsed: {time.perf_counter() - start_all:.2f} s.",
    ]
    (OUT / "Step2B_Summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("Step 2-B computations and outputs completed", flush=True)


if __name__ == "__main__":
    main()