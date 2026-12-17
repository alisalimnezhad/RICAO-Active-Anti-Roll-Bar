from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_1c")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import Bounds, LinearConstraint, minimize

HERE = Path(__file__).resolve().parent
AFTER = HERE.parents[1]
WORKSPACE = HERE.parents[3]
OUT = AFTER / "outputs" / "package1"
V14_PATH = WORKSPACE / "Github_RICAO" / "certified_aarb_v14_combined_robustness" / "study.py"
SPEC_SUMMARY = WORKSPACE / "Github_RICAO" / "certified_aarb_v14_combined_robustness" / "outputs" / "results_summary.json"
SPEC = __import__("importlib.util", fromlist=["spec_from_file_location"]).spec_from_file_location("readonly_v14_for_step1c", V14_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load archived model module: {V14_PATH}")
V14 = __import__("importlib.util", fromlist=["module_from_spec"]).module_from_spec(SPEC)
sys.modules[SPEC.name] = V14
SPEC.loader.exec_module(V14)

BASE = V14.v4.v3.base
H = float(BASE.H)
N = int(BASE.N)
AMP = float(BASE.AMP)
I0 = float(BASE.I0)
DELAY_SAMPLES = np.asarray(BASE.DELAYS, dtype=int)
STATE_SCALE = np.asarray(BASE.STATE_SCALE, dtype=float)
SCALE = np.diag(STATE_SCALE)
SCALE_INV = np.diag(1.0 / STATE_SCALE)
MATCH_CAPS_A = np.array([5.274, 4.151], dtype=float) / 1000.0
FULL_CAPS_A = np.array([20.0, 20.0], dtype=float) / 1000.0
WEIGHT_LEVELS = (0.1, 1.0, 10.0, 100.0)
SEARCH_VERSION = "step1c-discrete-lqr-grid-v1"
PHASE_COUNTS = (5, 41, 81)
ROW_END = " " + chr(92) * 2
MPC_NP = 8
MPC_NC = 4
MPC_SUBSTEPS = 4
MPC_WEIGHTS = {"front_ltr": 1.0, "rear_ltr": 1.0, "body_roll": 0.1, "normalized_current": 0.02}


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(value), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(plain(row.get(key)), separators=(",", ":")) if isinstance(row.get(key), (list, dict)) else row.get(key) for key in fields})


def load_matrix(path: Path, shape=(2, 6), skip_header=False) -> np.ndarray:
    array = np.loadtxt(path, delimiter=",", skiprows=int(skip_header), dtype=float)
    return np.asarray(array, dtype=float).reshape(shape)


def load_assets():
    baseline_gain, rear_fir = V14.nominal_assets()
    fair_balanced = load_matrix(WORKSPACE / "Github_RICAO" / "certified_aarb_v3" / "outputs" / "fair_current_balanced_coefficients.csv")
    fair_rear = load_matrix(WORKSPACE / "Github_RICAO" / "certified_aarb_v3" / "outputs" / "fair_current_rear_protected_coefficients.csv")
    full_balanced_path = WORKSPACE / "Github_RICAO" / "certified_aarb_v2" / "outputs" / "controller_coefficients_20mA.csv"
    full_balanced_table = np.loadtxt(full_balanced_path, delimiter=",", skiprows=1)
    full_balanced = np.vstack([full_balanced_table[:, 2], full_balanced_table[:, 3]])
    return {
        "sampled_lqr_baseline": np.asarray(baseline_gain, dtype=float),
        "equal_current_balanced_fir": fair_balanced,
        "equal_current_rear_protected_fir": fair_rear,
        "20ma_balanced_fir": full_balanced,
        "20ma_rear_protected_fir": rear_fir,
    }


def phase_operators(study, phases: int):
    times = np.linspace(0.0, study.h, int(phases))
    return [(float(t), *BASE.foh_zoh_lift(study.A, study.B, study.D, float(t), study.h)) for t in times]


def set_gain(study, gain: np.ndarray) -> None:
    study.K = np.asarray(gain, dtype=float).copy()
    study.ac = study.ad - study.bd_phys @ study.K
    study.rho_closed = float(np.max(np.abs(np.linalg.eigvals(study.ac))))
    study._start_maps = study._build_start_maps()
    study._map_cache = {}


def fast_maps(study, operators):
    X, U = study._start_maps
    knot = study.n - 1
    all_maps = np.zeros((len(operators), 16, 13, study.n))
    for phase, (_, At, Bt, G0t, G1t) in enumerate(operators):
        Xp = np.einsum("ab,qbn->qan", At, X)
        Xp += np.einsum("ab,qbn->qan", Bt, U)
        Xp[0] += np.outer(G0t * AMP, study._selector(knot))
        Xp[0] += np.outer(G1t * AMP, study._selector(knot + 1))
        out = np.einsum("ia,qan->iqn", study.C, Xp)
        out += np.einsum("ij,qjn->iqn", study.Du, U)
        tau = operators[phase][0]
        lam = float(tau / study.h)
        delta_map = AMP * ((1.0 - lam) * study._selector(knot) + lam * study._selector(knot + 1))
        out[:, 0] += study.Ddelta[:, None] * delta_map[None, :]
        all_maps[phase] = out
    return all_maps


def evaluate_from_maps(study, maps, fir, phases):
    fir = np.asarray(fir, dtype=float).reshape(-1)
    combined = study.combine_maps(maps, fir)
    upper = np.zeros((len(maps), 16))
    primal = np.zeros_like(upper)
    corrections = np.zeros_like(upper)
    witnesses = [[None] * 16 for _ in range(len(maps))]
    for phase in range(len(maps)):
        for output in range(16):
            bound, witness, feasible, correction = study.support(combined[phase, output], return_witness=True)
            upper[phase, output] = bound
            primal[phase, output] = feasible
            corrections[phase, output] = correction
            witnesses[phase][output] = witness
    spacing = study.h / (int(phases) - 1)
    interpolation, second, vbar = study._intersample_correction(fir, spacing)
    continuous = np.max(upper, axis=0) + interpolation
    return {
        "phase_upper": upper,
        "phase_primal": primal,
        "support_corrections": corrections,
        "grid_upper": np.max(upper, axis=0),
        "interpolation_correction": interpolation,
        "continuous_upper": continuous,
        "second_derivative_bound": second,
        "interval_start_bound": vbar,
        "witnesses": witnesses,
    }


def lqr_gain(study, weights):
    w_front, w_rear, w_roll, r_front, r_rear = map(float, weights)
    a = SCALE_INV @ study.ad @ SCALE
    b = SCALE_INV @ (study.bd_phys * I0)
    c = np.vstack([study.C[0], study.C[1], study.C[13]]) @ SCALE
    q = w_front * np.outer(c[0], c[0]) + w_rear * np.outer(c[1], c[1]) + w_roll * np.outer(c[2], c[2])
    r = np.diag([r_front, r_rear])
    p = solve_discrete_are(a, b, q, r)
    k_norm = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    return I0 * k_norm @ SCALE_INV


def other_output_max(output):
    return float(np.max(np.asarray(output)[4:16]))


def authority_feasibility(output, caps):
    output = np.asarray(output, dtype=float)
    current_ok = bool(output[2] <= caps[0] / I0 + 1e-9 and output[3] <= caps[1] / I0 + 1e-9)
    other_ok = bool(other_output_max(output) <= 1.0 + 1e-9)
    return current_ok and other_ok, current_ok, other_ok


def candidate_specs():
    for index, weights in enumerate(itertools.product(WEIGHT_LEVELS, repeat=5)):
        yield index, tuple(float(x) for x in weights)


def run_search(study, nominal_gain, ops5, ops41, ops81, force=False):
    checkpoint = OUT / "systematic_lqr_search_checkpoint.json"
    if checkpoint.exists() and not force:
        cached = json.loads(checkpoint.read_text(encoding="utf-8"))
        if cached.get("version") == SEARCH_VERSION and cached.get("completed") == 1024:
            coarse_rows = cached["candidates"]
        else:
            coarse_rows = list(cached.get("candidates", [])) if cached.get("version") == SEARCH_VERSION else []
    else:
        coarse_rows = []
    done = {int(row["candidate_id"]) for row in coarse_rows}
    started = time.perf_counter()
    if len(done) < 1024:
        for candidate_id, weights in candidate_specs():
            if candidate_id in done:
                continue
            row = {"candidate_id": candidate_id, "weights": list(weights), "status": "dare_error"}
            try:
                gain = lqr_gain(study, weights)
                set_gain(study, gain)
                row["rho"] = float(study.rho_closed)
                row["status"] = "unstable" if study.rho_closed >= 1.0 else "stable"
                if study.rho_closed < 1.0:
                    evaluation = evaluate_from_maps(study, fast_maps(study, ops5), np.zeros(12), 5)
                    out = evaluation["continuous_upper"]
                    row.update({
                        "U_front_5phase": float(out[0]), "U_rear_5phase": float(out[1]),
                        "current_front_utilization_5phase": float(out[2]),
                        "current_rear_utilization_5phase": float(out[3]),
                        "max_other_utilization_5phase": other_output_max(out),
                        "worst_ltr_5phase": float(max(out[0], out[1])),
                        "rear_baseline_witness_lower_5phase": float(np.max(evaluation["phase_primal"][:, 1])),
                    })
                    for mode, caps in (("matched", MATCH_CAPS_A), ("full", FULL_CAPS_A)):
                        feasible, current_ok, other_ok = authority_feasibility(out, caps)
                        row[f"{mode}_coarse_feasible"] = feasible
                        row[f"{mode}_coarse_current_ok"] = current_ok
                        row[f"{mode}_coarse_other_ok"] = other_ok
                        row[f"{mode}_coarse_rear_test"] = bool(out[1] <= row["rear_baseline_witness_lower_5phase"])
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            coarse_rows.append(row)
            if len(coarse_rows) % 32 == 0 or len(coarse_rows) == 1024:
                write_json(checkpoint, {"version": SEARCH_VERSION, "completed": len(coarse_rows), "candidates": coarse_rows})
                print(f"LQR screen {len(coarse_rows)}/1024; elapsed {time.perf_counter()-started:.1f}s", flush=True)
    write_json(checkpoint, {"version": SEARCH_VERSION, "completed": len(coarse_rows), "candidates": coarse_rows})

    stable = [row for row in coarse_rows if row.get("status") == "stable" and "worst_ltr_5phase" in row]
    detailed = {int(row["candidate_id"]): row for row in coarse_rows}
    finalists = set()
    def coarse_violation(row, caps):
        return max(0.0, row.get("current_front_utilization_5phase", math.inf) - caps[0]/I0,
                   row.get("current_rear_utilization_5phase", math.inf) - caps[1]/I0,
                   row.get("max_other_utilization_5phase", math.inf) - 1.0)
    for mode in ("matched", "full"):
        caps = MATCH_CAPS_A if mode == "matched" else FULL_CAPS_A
        for objective in ("balanced", "rear_protected"):
            def key(row):
                feasible = row.get(f"{mode}_coarse_feasible", False)
                metric = row.get("worst_ltr_5phase", math.inf) if objective == "balanced" else row.get("U_front_5phase", math.inf)
                return (0 if feasible else 1, coarse_violation(row, caps), metric, row["candidate_id"])
            ranked = sorted(stable, key=key)
            finalists.update(int(r["candidate_id"]) for r in ranked[:12])
        # Retain rear-LTR minima as well as the front-ordered shortlist.
        rear_ranked = sorted(stable, key=lambda row: (
            0 if row.get(f"{mode}_coarse_feasible", False) else 1,
            coarse_violation(row, caps), row.get("U_rear_5phase", math.inf), row["candidate_id"]))
        finalists.update(int(r["candidate_id"]) for r in rear_ranked[:12])

    # The published LQR baseline is included as an explicit reference, not counted as a DARE-grid candidate.
    set_gain(study, nominal_gain)
    baseline5 = evaluate_from_maps(study, fast_maps(study, ops5), np.zeros(12), 5)
    baseline41 = evaluate_from_maps(study, fast_maps(study, ops41), np.zeros(12), 41)
    baseline81 = evaluate_from_maps(study, fast_maps(study, ops81), np.zeros(12), 81)
    baseline_lower = {5: float(np.max(baseline5["phase_primal"][:, 1])),
                      41: float(np.max(baseline41["phase_primal"][:, 1])),
                      81: float(np.max(baseline81["phase_primal"][:, 1]))}

    full41 = {}
    for candidate_id in sorted(finalists):
        row = detailed[candidate_id]
        weights = row["weights"]
        try:
            gain = lqr_gain(study, weights)
            set_gain(study, gain)
            if study.rho_closed >= 1.0:
                row["status_41"] = "unstable"
                continue
            ev = evaluate_from_maps(study, fast_maps(study, ops41), np.zeros(12), 41)
            out = ev["continuous_upper"]
            row["rho_41"] = float(study.rho_closed)
            row["outputs_41"] = list(map(float, out))
            row["worst_ltr_41"] = float(max(out[0], out[1]))
            row["rear_margin_41"] = float(baseline_lower[41] - out[1])
            row["rear_test_41"] = bool(row["rear_margin_41"] >= -1e-10)
            for mode, caps in (("matched", MATCH_CAPS_A), ("full", FULL_CAPS_A)):
                feasible, current_ok, other_ok = authority_feasibility(out, caps)
                row[f"{mode}_feasible_41"] = feasible
                row[f"{mode}_current_ok_41"] = current_ok
                row[f"{mode}_other_ok_41"] = other_ok
            row["status_41"] = "evaluated"
            full41[candidate_id] = ev
        except Exception as exc:
            row["status_41"] = "evaluation_error"
            row["error_41"] = f"{type(exc).__name__}: {exc}"

    refine_ids = set()
    for mode in ("matched", "full"):
        for objective in ("balanced", "rear_protected"):
            def rank41(row):
                feasible = row.get(f"{mode}_feasible_41", False)
                rear_ok = row.get("rear_test_41", False)
                outputs = row.get("outputs_41", [math.inf] * 16)
                caps = MATCH_CAPS_A if mode == "matched" else FULL_CAPS_A
                violation = max(0.0, outputs[2] - caps[0]/I0, outputs[3] - caps[1]/I0,
                                max(outputs[4:16]) - 1.0)
                if objective == "balanced":
                    metric, rear_priority = max(outputs[0], outputs[1]), 0
                else:
                    metric, rear_priority = (outputs[0], 0) if rear_ok else (outputs[1], 1)
                return (0 if feasible else 1, rear_priority, violation, metric, row["candidate_id"])
            ranked = sorted((detailed[i] for i in finalists), key=rank41)
            refine_ids.update(int(r["candidate_id"]) for r in ranked[:3])

    full81 = {}
    for candidate_id in sorted(refine_ids):
        row = detailed[candidate_id]
        try:
            gain = lqr_gain(study, row["weights"])
            set_gain(study, gain)
            if study.rho_closed >= 1.0:
                row["status_81"] = "unstable"
                continue
            ev = evaluate_from_maps(study, fast_maps(study, ops81), np.zeros(12), 81)
            out = ev["continuous_upper"]
            row["rho_81"] = float(study.rho_closed)
            row["outputs_81"] = list(map(float, out))
            row["worst_ltr_81"] = float(max(out[0], out[1]))
            row["rear_margin_81"] = float(baseline_lower[81] - out[1])
            row["rear_test_81"] = bool(row["rear_margin_81"] >= -1e-10)
            for mode, caps in (("matched", MATCH_CAPS_A), ("full", FULL_CAPS_A)):
                feasible, current_ok, other_ok = authority_feasibility(out, caps)
                row[f"{mode}_feasible_81"] = feasible
                row[f"{mode}_current_ok_81"] = current_ok
                row[f"{mode}_other_ok_81"] = other_ok
            row["status_81"] = "evaluated"
            full81[candidate_id] = ev
        except Exception as exc:
            row["status_81"] = "evaluation_error"
            row["error_81"] = f"{type(exc).__name__}: {exc}"

    chosen = {}
    for mode in ("matched", "full"):
        for objective in ("balanced", "rear_protected"):
            key_feas = f"{mode}_feasible_81"
            eligible = [r for r in detailed.values() if r.get("status_81") == "evaluated" and r.get(key_feas, False)]
            if objective == "rear_protected":
                eligible = [r for r in eligible if r.get("rear_test_81", False)]
            if objective == "balanced":
                eligible.sort(key=lambda r: (r.get("worst_ltr_81", math.inf), r["candidate_id"]))
            else:
                eligible.sort(key=lambda r: (r.get("outputs_81", [math.inf])[0], r["candidate_id"]))
            chosen[f"{mode}_{objective}"] = eligible[0] if eligible else None

    summary = {
        "version": SEARCH_VERSION,
        "design": "Discrete-time LQR via SciPy solve_discrete_are; independent log-grid weights on front LTR, rear LTR, body roll, front normalized current, rear normalized current.",
        "candidate_count": len(coarse_rows), "stable_count": sum(r.get("status") == "stable" for r in coarse_rows),
        "screening_phases": 5, "verification_phases": [41, 81],
        "weight_levels": list(WEIGHT_LEVELS), "candidate_results": coarse_rows,
        "verified_candidates": [detailed[i] for i in sorted(finalists)],
        "refined_candidates": [detailed[i] for i in sorted(refine_ids)],
        "chosen": {key: (None if row is None else {k: row.get(k) for k in (
            "candidate_id", "weights", "rho_81", "outputs_81", "worst_ltr_81", "rear_margin_81", "rear_test_81",
            "matched_feasible_81", "full_feasible_81")}) for key, row in chosen.items()},
        "baseline_sampled_lqr": {
            "gain": study.K.tolist(), "phase5_outputs": baseline5["continuous_upper"].tolist(),
            "phase41_outputs": baseline41["continuous_upper"].tolist(), "phase81_outputs": baseline81["continuous_upper"].tolist(),
            "rear_feasible_witness_lower": baseline_lower,
        },
        "archived_48_point_discrete_lqr": {"reported_worst_ltr_upper": 0.158, "source": "existing Table 6 authority comparison; gain/weights not archived for new trajectory replay"},
        "five_ms_delay_aware_feedback_only": {"archived_gain_scale": 0.180, "archived_170_plant_worst_ltr_upper": 0.047, "scope": "different 5 ms delayed-feedback redesign; not treated as a 20 ms support-LP comparator"},
    }
    write_json(OUT / "systematic_discrete_lqr_search.json", summary)
    write_csv(OUT / "systematic_discrete_lqr_search.csv", coarse_rows)
    try:
        checkpoint.unlink()
    except FileNotFoundError:
        pass
    return summary, chosen, detailed


def load_reference_steering():
    source = WORKSPACE / "Github_RICAO" / "validation" / "data" / "steering.csv"
    data = np.loadtxt(source, delimiter=",", skiprows=1)
    times = np.arange(N + 1, dtype=float) * H
    delta = np.interp(times, data[:, 0], data[:, 1])
    normalized = delta / AMP
    max_rate = float(np.max(np.abs(np.diff(delta) / H)))
    return normalized[1:], {
        "source": "Github_RICAO/validation/data/steering.csv; manuscript identifies it as digitized from Vu et al. (2017), Fig. 7",
        "simulated_window_s": [0.0, N * H],
        "peak_steering_deg": float(np.rad2deg(np.max(np.abs(delta)))),
        "max_knot_rate_deg_s": float(np.rad2deg(max_rate)),
        "inside_declared_polytope": bool(np.max(np.abs(normalized)) <= 1.0 + 1e-10 and np.max(np.abs(np.diff(np.r_[0.0, normalized]))) <= 0.05 + 1e-10),
        "scope": "first four seconds of the published digitized trace; it is retained unscaled and is outside the declared 2-degree/5-degree-per-second family if the measured values exceed those limits",
    }


def high_rate_witness():
    # Triangle wave with exactly 0.05 normalized knot increments and |w|<=1.
    k = np.arange(N + 1, dtype=int)
    phase = k % 80
    full = np.where(phase <= 20, phase * 0.05,
                    np.where(phase <= 60, 1.0 - (phase - 20) * 0.05,
                             -1.0 + (phase - 60) * 0.05))
    full[0] = 0.0
    return full[1:]


def support_trajectories(study, baseline_gain, rear_fir, ops81):
    set_gain(study, baseline_gain)
    ev = evaluate_from_maps(study, fast_maps(study, ops81), rear_fir.reshape(-1), 81)
    choices = [("critical_front_ltr_witness", 0), ("critical_rear_ltr_witness", 1)]
    max_current = max((float(np.max(ev["phase_upper"][:, output])), phase, output)
                      for output in (2, 3) for phase in range(81))
    choices.append(("critical_peak_current_witness", max_current[2]))
    trajectories = {}
    for name, output in choices:
        phase = int(np.argmax(ev["phase_upper"][:, output]))
        trajectories[name] = np.asarray(ev["witnesses"][phase][output], dtype=float)
    return trajectories, ev


def steering_pair(w, k, h, period):
    full = np.r_[0.0, np.asarray(w, dtype=float)]
    start_t = k * period
    end_t = start_t + h
    grid = np.arange(len(full) + 1, dtype=float) * period
    return float(np.interp(start_t, grid, full)), float(np.interp(end_t, grid, full))


def make_mpc_prediction(study, x0, full_w, k, ops, npred=MPC_NP, ncontrol=MPC_NC, sample=H):
    variables = 2 * ncontrol
    offset = np.asarray(x0, dtype=float).copy()
    state_map = np.zeros((10, variables))
    output_rows = []
    output_offsets = []
    objective_rows = []
    objective_offsets = []
    objective_weights = np.zeros(16)
    objective_weights[0] = MPC_WEIGHTS["front_ltr"]
    objective_weights[1] = MPC_WEIGHTS["rear_ltr"]
    objective_weights[13] = MPC_WEIGHTS["body_roll"]
    ops_by_tau = {round(item[0], 12): item[1:] for item in ops}
    sub_times = np.linspace(0.0, sample, MPC_SUBSTEPS + 1)[1:]
    steering_times = np.arange(len(full_w), dtype=float) * H
    for j in range(npred):
        ci = min(j, ncontrol - 1)
        selector = np.zeros((2, variables))
        selector[0, 2 * ci] = 1.0
        selector[1, 2 * ci + 1] = 1.0
        t0 = (k + j) * H
        d0 = AMP * float(np.interp(t0, steering_times, full_w))
        d1 = AMP * float(np.interp(t0 + H, steering_times, full_w))
        for tau in sub_times:
            At, Bt, G0t, G1t = ops_by_tau[round(float(tau), 12)]
            xoff = At @ offset + G0t * d0 + G1t * d1
            xmap = At @ state_map + Bt @ (I0 * selector)
            lam = float(tau / sample)
            delta = (1.0 - lam) * d0 + lam * d1
            yoff = study.C @ xoff + study.Ddelta * delta
            ymap = study.C @ xmap + study.Du @ (I0 * selector)
            output_offsets.extend(yoff[4:16])
            output_rows.extend(ymap[4:16])
            if abs(float(tau) - sample) <= 1e-12:
                objective_offsets.append(yoff)
                objective_rows.append(ymap)
        At, Bt, G0t, G1t = ops_by_tau[round(float(sample), 12)]
        offset = At @ offset + G0t * d0 + G1t * d1
        state_map = At @ state_map + Bt @ (I0 * selector)
    cmat = np.asarray(objective_rows, dtype=float)
    coff = np.asarray(objective_offsets, dtype=float)
    omat = np.asarray(output_rows, dtype=float)
    ooff = np.asarray(output_offsets, dtype=float)
    return cmat, coff, omat, ooff


def solve_mpc(study, x, full_w, k, ops5, warm, cap_a=FULL_CAPS_A):
    t0 = time.perf_counter()
    cmat, coff, omat, ooff = make_mpc_prediction(study, x, full_w, k, ops5)
    nvar = 2 * MPC_NC
    current_bounds = np.tile(cap_a / I0, MPC_NC)
    constraint = LinearConstraint(omat, -1.0 - ooff, 1.0 - ooff)
    q = np.zeros(16)
    q[0], q[1], q[13] = MPC_WEIGHTS["front_ltr"], MPC_WEIGHTS["rear_ltr"], MPC_WEIGHTS["body_roll"]
    r_weight = MPC_WEIGHTS["normalized_current"]

    def objective(decision):
        total = 0.0
        gradient = np.zeros(nvar)
        for step in range(MPC_NP):
            y = coff[step] + cmat[step] @ decision
            weighted = q * y
            total += float(y @ weighted)
            gradient += 2.0 * (cmat[step].T @ weighted)
        for index, value in enumerate(decision):
            total += r_weight * value * value
            gradient[index] += 2.0 * r_weight * value
        return total, gradient

    xinit = np.zeros(nvar) if warm is None else np.asarray(warm, dtype=float).copy()
    xinit = np.clip(xinit, -current_bounds, current_bounds)
    try:
        result = minimize(lambda z: objective(z)[0], xinit, jac=lambda z: objective(z)[1],
                          method="SLSQP", bounds=Bounds(-current_bounds, current_bounds),
                          constraints=[constraint], options={"maxiter": 60, "ftol": 1e-7, "disp": False})
        elapsed = (time.perf_counter() - t0) * 1000.0
        feasible = bool(result.success and np.isfinite(result.x).all() and
                        np.max(np.abs(omat @ result.x + ooff)) <= 1.0 + 2e-5)
        if feasible:
            shifted = np.r_[result.x[2:], result.x[-2:]]
            return np.asarray(result.x[:2]) * I0, shifted, {"success": True, "fallback": False,
                    "iterations": int(result.nit), "status": int(result.status), "message": str(result.message), "online_ms": elapsed}
        return None, warm, {"success": False, "fallback": True, "iterations": int(getattr(result, "nit", 0)),
                            "status": int(getattr(result, "status", -1)), "message": str(getattr(result, "message", "infeasible constraints")), "online_ms": elapsed}
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return None, warm, {"success": False, "fallback": True, "iterations": 0, "status": -2,
                            "message": f"{type(exc).__name__}: {exc}", "online_ms": elapsed}


def simulate_20ms(study, w, controller, gain=None, fir=None, clip_caps=None, ops=None):
    x = np.zeros(10)
    full_w = np.r_[0.0, np.asarray(w, dtype=float)]
    segments = []
    controller_log = {"solve_ms": [], "fallback_count": 0, "fallback_messages": [], "iterations": [],
                      "saturation_updates": 0, "saturated_channel_updates": 0}
    warm = None
    ops_by_tau = {round(item[0], 12): item[1:] for item in ops}
    local_times = np.linspace(0.0, H, MPC_SUBSTEPS + 1)
    for k in range(N):
        if controller == "mpc":
            control, warm, event = solve_mpc(study, x, full_w, k, ops, warm)
            controller_log["solve_ms"].append(float(event["online_ms"]))
            controller_log["iterations"].append(int(event["iterations"]))
            if not event["success"]:
                controller_log["fallback_count"] += 1
                controller_log["fallback_messages"].append(event["message"])
                control = -study.K @ x
                control = np.clip(control, -FULL_CAPS_A, FULL_CAPS_A)
        else:
            control = -np.asarray(gain) @ x
            if fir is not None:
                for axle in range(2):
                    for tap, delay in enumerate(DELAY_SAMPLES):
                        history_index = k - int(delay)
                        if history_index >= 0:
                            control[axle] += I0 * float(fir[axle, tap]) * full_w[history_index]
            if clip_caps is not None:
                clipped = np.abs(control) > clip_caps + 1e-12
                controller_log["saturation_updates"] += int(np.any(clipped))
                controller_log["saturated_channel_updates"] += int(np.count_nonzero(clipped))
                control = np.clip(control, -clip_caps, clip_caps)
        states = []
        deltas = []
        for tau in local_times:
            At, Bt, G0t, G1t = ops_by_tau[round(float(tau), 12)]
            delta0 = AMP * full_w[k]
            delta1 = AMP * full_w[k + 1]
            lam = float(tau / H)
            states.append(At @ x + Bt @ control + G0t * delta0 + G1t * delta1)
            deltas.append((1.0 - lam) * delta0 + lam * delta1)
        segments.append({"duration": H, "times": local_times.copy(), "states": np.asarray(states),
                         "control": np.asarray(control), "steering": np.asarray(deltas)})
        At, Bt, G0t, G1t = ops_by_tau[round(H, 12)]
        x = At @ x + Bt @ control + G0t * (AMP * full_w[k]) + G1t * (AMP * full_w[k + 1])
    return segments, controller_log


def simulate_20ms_delayed_feedback(study, w, gain, ops20, delay_ops):
    """20 ms current hold with exact 5 ms delayed state feedback and no FIR preview."""
    x = np.zeros(10)
    previous_x = np.zeros(10)
    previous_u = np.zeros(2)
    full_w = np.r_[0.0, np.asarray(w, dtype=float)]
    ops_by_tau = {round(item[0], 12): item[1:] for item in ops20}
    At_delay, Bt_delay, G0_delay, G1_delay = delay_ops
    local_times = np.linspace(0.0, H, MPC_SUBSTEPS + 1)
    segments = []
    for k in range(N):
        if k == 0:
            delayed_x = np.zeros(10)
        else:
            delayed_x = (At_delay @ previous_x + Bt_delay @ previous_u
                         + G0_delay * (AMP * full_w[k-1]) + G1_delay * (AMP * full_w[k]))
        control = -np.asarray(gain) @ delayed_x
        d0, d1 = AMP * full_w[k], AMP * full_w[k+1]
        states, deltas = [], []
        for tau in local_times:
            At, Bt, G0t, G1t = ops_by_tau[round(float(tau), 12)]
            lam = float(tau / H)
            states.append(At @ x + Bt @ control + G0t*d0 + G1t*d1)
            deltas.append((1-lam)*d0 + lam*d1)
        segments.append({"duration": H, "times": local_times.copy(), "states": np.asarray(states),
                         "control": np.asarray(control), "steering": np.asarray(deltas)})
        At, Bt, G0t, G1t = ops_by_tau[round(H, 12)]
        previous_x, previous_u = x.copy(), control.copy()
        x = At @ x + Bt @ control + G0t*d0 + G1t*d1
    return segments, {"solve_ms": [], "fallback_count": 0, "fallback_messages": [], "iterations": [],
                      "sample_period_ms": 20.0, "measurement_delay_ms": 5.0}

def trajectory_metrics(study, segments, controller_name, trajectory_name, log):
    times = []
    states = []
    currents = []
    steerings = []
    pwr_front_segments, pwr_rear_segments = [], []
    travel_integral = np.zeros(2)
    current_integral = np.zeros(2)
    duration = 0.0
    for idx, segment in enumerate(segments):
        local_t = np.asarray(segment["times"], dtype=float)
        xseg = np.asarray(segment["states"], dtype=float)
        useg = np.repeat(np.asarray(segment["control"], dtype=float)[None, :], len(local_t), axis=0)
        dseg = np.asarray(segment["steering"], dtype=float)
        output = xseg @ study.C.T + useg @ study.Du.T + dseg[:, None] * study.Ddelta[None, :]
        pfront = xseg[:, 6]
        xfront = xseg[:, 7]
        prear = xseg[:, 8]
        xrear = xseg[:, 9]
        qfront = 2.5 * xfront - 4.2e-11 * pfront
        qrear = 2.5 * xrear - 4.2e-11 * prear
        pfront_load = np.abs(pfront * qfront)
        prear_load = np.abs(prear * qrear)
        pwr_front_segments.append(pfront_load)
        pwr_rear_segments.append(prear_load)
        df = -xfront / 0.01 + 0.0239 / 0.01 * useg[:, 0]
        dr = -xrear / 0.01 + 0.0239 / 0.01 * useg[:, 1]
        travel_integral[0] += float(np.trapezoid(np.abs(df), local_t))
        travel_integral[1] += float(np.trapezoid(np.abs(dr), local_t))
        current_integral += np.trapezoid(useg ** 2, local_t, axis=0)
        duration += float(local_t[-1] - local_t[0])
        global_t = idx * segment["duration"] + local_t
        if idx:
            global_t, xseg, useg, dseg, output = global_t[1:], xseg[1:], useg[1:], dseg[1:], output[1:]
        times.extend(global_t.tolist())
        states.extend(xseg.tolist())
        currents.extend(useg.tolist())
        steerings.extend(dseg.tolist())
    states = np.asarray(states)
    currents = np.asarray(currents)
    steerings = np.asarray(steerings)
    times = np.asarray(times)
    outputs = states @ study.C.T + currents @ study.Du.T + steerings[:, None] * study.Ddelta[None, :]
    front_power = np.concatenate(pwr_front_segments)
    rear_power = np.concatenate(pwr_rear_segments)
    total_power = front_power + rear_power
    normalized_other = np.max(np.abs(outputs[:, 4:16]), axis=1)
    solve_ms = np.asarray(log.get("solve_ms", []), dtype=float)
    return {
        "controller": controller_name, "trajectory": trajectory_name,
        "duration_s": float(duration),
        "peak_front_LTR": float(np.max(np.abs(outputs[:, 0]))),
        "peak_rear_LTR": float(np.max(np.abs(outputs[:, 1]))),
        "peak_worst_axle_LTR": float(max(np.max(np.abs(outputs[:, 0])), np.max(np.abs(outputs[:, 1])))),
        "peak_front_current_mA": float(1000.0 * np.max(np.abs(currents[:, 0]))),
        "peak_rear_current_mA": float(1000.0 * np.max(np.abs(currents[:, 1]))),
        "peak_non_ltr_output_utilization": float(np.max(normalized_other)),
        "peak_front_load_power_W": float(np.max(front_power)),
        "peak_rear_load_power_W": float(np.max(rear_power)),
        "peak_total_load_power_W": float(np.max(total_power)),
        "front_load_energy_J": float(sum(float(np.trapezoid(p, seg["times"])) for p, seg in zip(pwr_front_segments, segments))),
        "rear_load_energy_J": float(sum(float(np.trapezoid(p, seg["times"])) for p, seg in zip(pwr_rear_segments, segments))),
        "total_load_energy_J": float(sum(float(np.trapezoid(pf + pr, seg["times"])) for pf, pr, seg in zip(pwr_front_segments, pwr_rear_segments, segments))),
        "front_current_RMS_mA": float(1000.0 * math.sqrt(current_integral[0] / duration)),
        "rear_current_RMS_mA": float(1000.0 * math.sqrt(current_integral[1] / duration)),
        "front_spool_travel_mm": float(1000.0 * travel_integral[0]),
        "rear_spool_travel_mm": float(1000.0 * travel_integral[1]),
        "median_online_solve_ms": float(np.median(solve_ms)) if len(solve_ms) else None,
        "max_online_solve_ms": float(np.max(solve_ms)) if len(solve_ms) else None,
        "mpc_fallback_count": int(log.get("fallback_count", 0)),
        "current_saturation_updates": int(log.get("saturation_updates", 0)),
        "saturated_channel_updates": int(log.get("saturated_channel_updates", 0)),
    }


def trajectory_controller_runs(study, chosen, detail_rows, assets, baseline_gain, rear_fir, trajectories, reference_metadata):
    full_selected = chosen.get("full_balanced")
    match_selected = chosen.get("matched_balanced")
    if full_selected is None:
        candidates = [r for r in detail_rows.values() if r.get("status_81") == "evaluated"]
        candidates.sort(key=lambda r: (r.get("worst_ltr_81", math.inf), r["candidate_id"]))
        full_selected = candidates[0] if candidates else None
    if match_selected is None:
        match_selected = full_selected
    if full_selected is None:
        raise RuntimeError("no stable discrete-LQR candidate available for trajectory comparison")
    full_gain = lqr_gain(study, full_selected["weights"])
    match_gain = lqr_gain(study, match_selected["weights"])
    stable_rows = [r for r in detail_rows.values() if r.get("status") == "stable"]
    stable_rows.sort(key=lambda r: (max(r.get("current_front_utilization_5phase", 0.0),
                                        r.get("current_rear_utilization_5phase", 0.0)),
                                    -r.get("worst_ltr_5phase", math.inf)), reverse=True)
    aggressive = lqr_gain(study, stable_rows[0]["weights"] if stable_rows else full_selected["weights"])
    set_gain(study, baseline_gain)
    ops20 = [(float(t), *BASE.foh_zoh_lift(study.A, study.B, study.D, float(t), H)) for t in np.linspace(0, H, MPC_SUBSTEPS + 1)]
    delayed_ops = BASE.foh_zoh_lift(study.A, study.B, study.D, H - 0.005, H)
    trajectories = dict(trajectories)
    trajectories["published_reference_first_4s"] = load_reference_steering()[0]
    trajectories["admissible_high_rate_triangle"] = high_rate_witness()
    trajectories = {key: np.asarray(value, dtype=float) for key, value in trajectories.items()}
    write_json(OUT / "step1c_trajectory_inputs.json", {
        "sample_period_s": H, "horizon_s": N * H, "normalized_knots": {key: val.tolist() for key, val in trajectories.items()},
        "published_reference_metadata": reference_metadata,
        "high_rate_max_abs_normalized": float(np.max(np.abs(np.r_[0.0, trajectories["admissible_high_rate_triangle"]]))),
        "high_rate_max_increment": float(np.max(np.abs(np.diff(np.r_[0.0, trajectories["admissible_high_rate_triangle"]])))),
    })
    profiles = [
        {"name": "Sampled LQR baseline", "gain": baseline_gain, "fir": None, "clip": None, "period": 0.02},
        {"name": "Equal-current balanced FIR", "gain": baseline_gain, "fir": assets["equal_current_balanced_fir"], "clip": None, "period": 0.02},
        {"name": "Equal-current rear-protected FIR", "gain": baseline_gain, "fir": assets["equal_current_rear_protected_fir"], "clip": None, "period": 0.02},
        {"name": "20 mA balanced FIR", "gain": baseline_gain, "fir": assets["20ma_balanced_fir"], "clip": None, "period": 0.02},
        {"name": "20 mA rear-protected FIR", "gain": baseline_gain, "fir": assets["20ma_rear_protected_fir"], "clip": None, "period": 0.02},
        {"name": "Systematically tuned discrete LQR (20 mA selection)", "gain": full_gain, "fir": None, "clip": None, "period": 0.02},
        {"name": "Systematically tuned discrete LQR (matched-cap selection)", "gain": match_gain, "fir": None, "clip": None, "period": 0.02},
        {"name": "Clipped discrete LQR (20 mA)", "gain": aggressive, "fir": None, "clip": FULL_CAPS_A, "period": 0.02},
        {"name": "Clipped discrete LQR (matched caps)", "gain": aggressive, "fir": None, "clip": MATCH_CAPS_A, "period": 0.02},
        {"name": "Constrained linear MPC", "gain": baseline_gain, "fir": None, "clip": FULL_CAPS_A, "period": 0.02, "mpc": True},
    ]
    rows = []
    fallback_by_trajectory = {}
    for trajectory_name, w in trajectories.items():
        full_w = np.r_[0.0, w]
        for profile in profiles:
            if profile.get("mpc"):
                segments, log = simulate_20ms(study, w, "mpc", gain=baseline_gain, clip_caps=FULL_CAPS_A, ops=ops20)
            else:
                segments, log = simulate_20ms(study, w, "fixed", gain=profile["gain"], fir=profile["fir"], clip_caps=profile["clip"], ops=ops20)
            row = trajectory_metrics(study, segments, profile["name"], trajectory_name, log)
            row["current_limit_label"] = "20 mA" if "20 mA" in profile["name"] or profile.get("mpc") else ("matched baseline channel-wise caps" if "matched" in profile["name"] else "unsaturated published/design policy")
            rows.append(row)
            if profile.get("mpc"):
                fallback_by_trajectory[trajectory_name] = {
                    "fallback_count": log["fallback_count"], "steps": N,
                    "median_online_solve_ms": row["median_online_solve_ms"],
                    "max_online_solve_ms": row["max_online_solve_ms"],
                    "solve_times_ms": list(map(float, log["solve_ms"])),
                    "failure_messages": log["fallback_messages"][:10],
                    "iterations_median": float(np.median(log["iterations"])) if log["iterations"] else None,
                }
        # The separate 5 ms delay-aware feedback-only point uses its published delay and scale; it is not a 20 ms controller.
        delayed_gain = 0.180 * baseline_gain
        segments, log = simulate_20ms_delayed_feedback(study, w, delayed_gain, ops20, delayed_ops)
        row = trajectory_metrics(study, segments, "5 ms delay-aware feedback-only", trajectory_name, log)
        row["current_limit_label"] = "20 ms current hold; 5 ms delayed state; archived gain scale 0.180"
        rows.append(row)
        if trajectory_name == "critical_front_ltr_witness":
            fallback_by_trajectory["5ms_comparator_metadata"] = {"sample_period_ms": 20.0, "measurement_delay_ms": 5.0, "gain_scale": 0.180, "online_solve_time": "fixed feedback arithmetic; not benchmarked here"}
    write_json(OUT / "constrained_controller_trajectory_metrics.json", {
        "method": "Identical sampled steering sequences; 5 ms exact plant substeps; results are trajectory simulations, not affine support-LP bounds.",
        "mpc": {"prediction_horizon_steps": MPC_NP, "control_horizon_steps": MPC_NC, "sample_period_ms": 20,
                "solver": "SciPy SLSQP with analytic objective gradient and linear output inequalities",
                "weights": MPC_WEIGHTS, "current_limit_mA": [20.0, 20.0], "preview": "perfect knowledge of the prescribed future steering over the finite prediction window",
                "constraints": "Table 3 normalized outputs 4--15 at 5 ms predicted substeps; axle LTR is interpretive and not constrained",
                "fallback": "clip sampled-LQR baseline current to +/-20 mA after nonconvergence or infeasible predicted inequalities",
                "total_fallback_count": int(sum(v.get("fallback_count", 0) for k, v in fallback_by_trajectory.items() if k != "5ms_comparator_metadata")),
                "steps_total": int(N * len(trajectories)),
                "median_online_solve_ms_all_steps": float(np.median([x for v in fallback_by_trajectory.values() for x in v.get("solve_times_ms", [])])),
                "max_online_solve_ms_all_steps": float(np.max([x for v in fallback_by_trajectory.values() for x in v.get("solve_times_ms", [])])),
                "fallback_by_trajectory": fallback_by_trajectory},
        "trajectories": {key: {"sample_count": int(len(val)), "max_abs_normalized": float(np.max(np.abs(val))),
                                "max_normalized_rate_increment": float(np.max(np.abs(np.diff(np.r_[0.0, val]))))}
                        for key, val in trajectories.items()},
        "results": rows,
    })
    write_csv(OUT / "constrained_controller_trajectory_metrics.csv", rows)
    return rows, trajectories


def main():
    parser = argparse.ArgumentParser(description="Step 1-C discrete-LQR, constrained-MPC, and hydraulic energy audit")
    parser.add_argument("--force-search", action="store_true", help="discard/rescreen all 1,024 DARE candidates")
    parser.add_argument("--reuse-trajectories", action="store_true", help="reuse an existing complete 55-record trajectory JSON and regenerate derived outputs")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    baseline_gain, rear_fir = V14.nominal_assets()
    assets = load_assets()
    study = V14.ParametricStudy(speed_kmh=70.0, feedback_gain=baseline_gain, phases=5)
    ops5, ops41, ops81 = (phase_operators(study, count) for count in PHASE_COUNTS)
    if args.reuse_trajectories:
        search = json.loads((OUT / "systematic_discrete_lqr_search.json").read_text(encoding="utf-8"))
        assert search.get("candidate_count") == 1024 and search.get("stable_count") == 1024
        chosen, detail_rows = search["chosen"], {}
        trajectory_path = OUT / "constrained_controller_trajectory_metrics.json"
        input_path = OUT / "step1c_trajectory_inputs.json"
        trajectory_cache = json.loads(trajectory_path.read_text(encoding="utf-8"))
        input_cache = json.loads(input_path.read_text(encoding="utf-8"))
        assert len(trajectory_cache.get("results", [])) == 55
        assert trajectory_cache.get("mpc", {}).get("steps_total") == 1000
        rows = trajectory_cache["results"]
        all_trajectories = trajectory_cache["trajectories"]
        reference_metadata = input_cache["published_reference_metadata"]
    else:
        search, chosen, detail_rows = run_search(study, baseline_gain, ops5, ops41, ops81, force=args.force_search)
        trajectories, _ = support_trajectories(study, baseline_gain, rear_fir, ops81)
        reference_w, reference_metadata = load_reference_steering()
        reference_metadata["inside_declared_polytope"] = bool(
            np.max(np.abs(np.r_[0.0, reference_w])) <= 1.0 + 1e-10 and
            np.max(np.abs(np.diff(np.r_[0.0, reference_w]))) <= 0.05 + 1e-10
        )
        rows, all_trajectories = trajectory_controller_runs(study, chosen, detail_rows, assets, baseline_gain, rear_fir, trajectories, reference_metadata)
    trajectory_audit = json.loads((OUT / "constrained_controller_trajectory_metrics.json").read_text(encoding="utf-8"))
    mpc_audit = trajectory_audit["mpc"]
    mpc_rows = [row for row in rows if row["controller"] == "Constrained linear MPC"]
    fallback_count = int(mpc_audit["total_fallback_count"])
    mpc_solve_median = float(mpc_audit["median_online_solve_ms_all_steps"])
    family_names = {"critical_front_ltr_witness", "critical_rear_ltr_witness", "critical_peak_current_witness", "admissible_high_rate_triangle"}
    family_fallback_count = int(sum(row["mpc_fallback_count"] for row in mpc_rows if row["trajectory"] in family_names))

    search_tex = [r"\begin{tabular}{p{7cm}rrrl}", r"\toprule",
        r"Benchmark / selection & $U_F$ & $U_R$ & Worst axle & One-sided rear test " + ROW_END, r"\midrule"]
    baseline_outputs = search["baseline_sampled_lqr"]["phase81_outputs"]
    search_tex.append(f"Sampled LQR baseline & {baseline_outputs[0]:.6f} & {baseline_outputs[1]:.6f} & {max(baseline_outputs[0], baseline_outputs[1]):.6f} & baseline " + ROW_END)
    archived_bound = search["archived_48_point_discrete_lqr"]["reported_worst_ltr_upper"]
    search_tex.append(f"Archived 48-point discrete LQR & -- & -- & {archived_bound:.6f} & gain unavailable " + ROW_END)
    for mode, cap_label in (("matched", "Matched-cap selection"), ("full", r"20 mA-authority selection")):
        balanced = search["chosen"].get(f"{mode}_balanced")
        rear = search["chosen"].get(f"{mode}_rear_protected")
        for label, selected in (("balanced discrete LQR", balanced), ("rear-protected discrete LQR", rear)):
            if selected is None:
                search_tex.append(f"Systematic {cap_label}, {label} & -- & -- & -- & no verified feasible member " + ROW_END)
            else:
                out = selected["outputs_81"]
                rear_test = "pass" if selected.get("rear_test_81") else "fail"
                search_tex.append(f"Systematic {cap_label}, {label} & {out[0]:.6f} & {out[1]:.6f} & {max(out[0],out[1]):.6f} & {rear_test} " + ROW_END)
    search_tex.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / "systematic_discrete_lqr_search.tex").write_text("\n".join(search_tex) + "\n", encoding="utf-8")

    trajectory_labels = {
        "critical_front_ltr_witness": "Front-LTR support witness",
        "critical_rear_ltr_witness": "Rear-LTR support witness",
        "critical_peak_current_witness": "Peak-current support witness",
        "published_reference_first_4s": "Published reference (first 4 s; out of family)",
        "admissible_high_rate_triangle": "Admissible high-rate triangle",
    }

    compact_rows = []
    for controller in dict.fromkeys(row["controller"] for row in rows):
        group = [r for r in rows if r["controller"] == controller and r["trajectory"] in family_names]
        is_mpc = controller == "Constrained linear MPC"
        compact_rows.append({
            "Controller": controller,
            "Peak front LTR": max(r["peak_front_LTR"] for r in group),
            "Peak rear LTR": max(r["peak_rear_LTR"] for r in group),
            "Peak current (mA)": max(max(r["peak_front_current_mA"], r["peak_rear_current_mA"]) for r in group),
            "Median MPC solve (ms)": mpc_solve_median if is_mpc else None,
            "Clipped updates": int(sum(r["current_saturation_updates"] for r in group)),
            "MPC fallbacks": fallback_count if is_mpc else 0,
        })
    comp_tex = [r"\begin{tabularx}{\textwidth}{Xrrrrrr}", r"\toprule",
        r"Controller & $\max R_F$ & $\max R_R$ & Peak current (mA) & MPC median (ms) & Clip updates & MPC fallback " + ROW_END, r"\midrule"]
    for row in compact_rows:
        solve = row["Median MPC solve (ms)"]
        comp_tex.append(f"{row['Controller']} & {row['Peak front LTR']:.5f} & {row['Peak rear LTR']:.5f} & {row['Peak current (mA)']:.3f} & {'--' if solve is None else f'{solve:.4f}'} & {row['Clipped updates']} & {row['MPC fallbacks']} " + ROW_END)
    comp_tex.extend([r"\bottomrule", r"\end{tabularx}"])
    (OUT / "constrained_controller_trajectory_metrics.tex").write_text("\n".join(comp_tex) + "\n", encoding="utf-8")

    case_tex = [r"\begingroup\small\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{>{\raggedright\arraybackslash}p{3.5cm}>{\raggedright\arraybackslash}p{2.7cm}rrrrr}",
        r"\caption{Per-trajectory closed-loop comparison; trajectory results are not affine support bounds.}\label{tab:step1c-trajectory-cases}\\",
        r"\toprule", r"Controller & Trajectory & $R_F$ & $R_R$ & Peak $|i|$ (mA) & Solve (ms) & Fallback " + ROW_END,
        r"\midrule", r"\endfirsthead", r"\toprule", r"Controller & Trajectory & $R_F$ & $R_R$ & Peak $|i|$ (mA) & Solve (ms) & Fallback " + ROW_END,
        r"\midrule", r"\endhead", r"\endfoot", r"\bottomrule", r"\endlastfoot"]
    for row in rows:
        trajectory = trajectory_labels.get(row["trajectory"], row["trajectory"])
        solve = row["median_online_solve_ms"]
        case_tex.append(f"{row['controller']} & {trajectory} & {row['peak_front_LTR']:.5f} & {row['peak_rear_LTR']:.5f} & {max(row['peak_front_current_mA'], row['peak_rear_current_mA']):.3f} & {'--' if solve is None else f'{solve:.4f}'} & {row['mpc_fallback_count']} " + ROW_END)
    case_tex.extend([r"\end{longtable}", r"\endgroup"])
    (OUT / "constrained_controller_trajectory_cases.tex").write_text("\n".join(case_tex) + "\n", encoding="utf-8")

    hydraulic_fields = ["controller", "trajectory", "peak_front_load_power_W", "peak_rear_load_power_W", "peak_total_load_power_W",
                        "total_load_energy_J", "front_current_RMS_mA", "rear_current_RMS_mA", "front_spool_travel_mm", "rear_spool_travel_mm"]
    hydraulic_rows = [{key: row[key] for key in hydraulic_fields} for row in rows]
    hyd_tex = [r"\begingroup\small\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{>{\raggedright\arraybackslash}p{3.5cm}>{\raggedright\arraybackslash}p{3.3cm}rrrr}", r"\caption{Hydraulic load power and energy for each controller/trajectory replay.}\label{tab:step1c-hydraulic-power}\\",
        r"\toprule", r"Controller & Trajectory & $P_{F,pk}$ (W) & $P_{R,pk}$ (W) & $P_{tot,pk}$ (W) & $E_{load}$ (J) " + ROW_END,
        r"\midrule", r"\endfirsthead", r"\toprule", r"Controller & Trajectory & $P_{F,pk}$ (W) & $P_{R,pk}$ (W) & $P_{tot,pk}$ (W) & $E_{load}$ (J) " + ROW_END,
        r"\midrule", r"\endhead", r"\endfoot", r"\bottomrule", r"\endlastfoot"]
    for row in hydraulic_rows:
        trajectory = trajectory_labels.get(row["trajectory"], row["trajectory"])
        hyd_tex.append(f"{row['controller']} & {trajectory} & {row['peak_front_load_power_W']:.3f} & {row['peak_rear_load_power_W']:.3f} & {row['peak_total_load_power_W']:.3f} & {row['total_load_energy_J']:.3f} " + ROW_END)
    hyd_tex.extend([r"\end{longtable}", r"\vspace{1em}", r"\begin{longtable}{>{\raggedright\arraybackslash}p{3.5cm}>{\raggedright\arraybackslash}p{3.3cm}rrrr}",
        r"\caption{RMS current and accumulated spool travel for each controller/trajectory replay.}\label{tab:step1c-hydraulic-actuation}\\",
        r"\toprule", r"Controller & Trajectory & $I_{F,rms}$ (mA) & $I_{R,rms}$ (mA) & $s_F$ (mm) & $s_R$ (mm) " + ROW_END,
        r"\midrule", r"\endfirsthead", r"\toprule", r"Controller & Trajectory & $I_{F,rms}$ (mA) & $I_{R,rms}$ (mA) & $s_F$ (mm) & $s_R$ (mm) " + ROW_END,
        r"\midrule", r"\endhead", r"\endfoot", r"\bottomrule", r"\endlastfoot"])
    for row in hydraulic_rows:
        trajectory = trajectory_labels.get(row["trajectory"], row["trajectory"])
        hyd_tex.append(f"{row['controller']} & {trajectory} & {row['front_current_RMS_mA']:.3f} & {row['rear_current_RMS_mA']:.3f} & {row['front_spool_travel_mm']:.3f} & {row['rear_spool_travel_mm']:.3f} " + ROW_END)
    hyd_tex.extend([r"\end{longtable}", r"\endgroup"])
    (OUT / "hydraulic_power_energy.tex").write_text("\n".join(hyd_tex) + "\n", encoding="utf-8")
    write_csv(OUT / "hydraulic_power_energy.csv", hydraulic_rows)
    write_json(OUT / "hydraulic_power_energy.json", {
        "definition": "Q_L=K_x X_v-K_P P; load power is |P Q_L|; total load energy is integral(|P_F Q_L,F|+|P_R Q_L,R|) dt. Pump efficiency and thermal losses are excluded.",
        "integration": "Exact plant propagation under held current, sampled every 5 ms; each hold interval integrated using numpy.trapezoid.",
        "results": hydraulic_rows,
    })
    front_witness_summary_names = ["Sampled LQR baseline", "Equal-current rear-protected FIR", "20 mA balanced FIR",
                                   "20 mA rear-protected FIR", "Constrained linear MPC"]
    front_witness_summary = []
    for controller in front_witness_summary_names:
        row = next(r for r in rows if r["controller"] == controller and r["trajectory"] == "critical_front_ltr_witness")
        front_witness_summary.append({key: row[key] for key in (
            "controller", "peak_front_LTR", "peak_rear_LTR", "peak_total_load_power_W", "total_load_energy_J")})
    write_json(OUT / "hydraulic_power_energy_front_witness_summary.json", {
        "trajectory": "critical_front_ltr_witness",
        "scope": "Same front-LTR support witness replayed through each controller; trajectory simulation, not a support bound for each closed-loop policy.",
        "results": front_witness_summary,
    })
    write_csv(OUT / "hydraulic_power_energy_front_witness_summary.csv", front_witness_summary)
    front_hyd_tex = [r"\begin{tabular}{p{5.4cm}rrrr}", r"\toprule",
        r"Controller & $\max R_F$ & $\max R_R$ & $P_{tot,pk}$ (W) & $E_{load}$ (J) " + ROW_END, r"\midrule"]
    for row in front_witness_summary:
        front_hyd_tex.append(f"{row['controller']} & {row['peak_front_LTR']:.5f} & {row['peak_rear_LTR']:.5f} & {row['peak_total_load_power_W']:.3f} & {row['total_load_energy_J']:.3f} " + ROW_END)
    front_hyd_tex.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / "hydraulic_power_energy_front_witness_summary.tex").write_text("\n".join(front_hyd_tex) + "\n", encoding="utf-8")
    # Replace the temporary search checkpoint by final outputs and write a human-readable handoff.
    summary_lines = [
        "# Step 1-C Summary", "", "Status: **COMPLETED; sampled linear-model diagnostics only**", "",
        f"Systematic discrete-time LQR: {search['candidate_count']} independent five-axis weight combinations using SciPy `solve_discrete_are`; {search['stable_count']} are Schur-stable. Five-phase support-LP screening is followed by 41/81-phase checks of the ranked shortlist.",
        "", "## Best verified designs", "",
    ]
    for key in ("matched_balanced", "matched_rear_protected", "full_balanced", "full_rear_protected"):
        item = search["chosen"].get(key)
        if item is None:
            summary_lines.append(f"- `{key}`: no feasible candidate passed the 81-phase screen in the verified shortlist.")
        else:
            o = item["outputs_81"]
            summary_lines.append(f"- `{key}`: candidate {item['candidate_id']}, weights {item['weights']}; $U_F={o[0]:.8f}$, $U_R={o[1]:.8f}$, worst axle {max(o[0],o[1]):.8f}; rear comparison `{item.get('rear_test_81')}`.")
    summary_lines.extend([
        "", "## Trajectory and energy scope", "",
        f"- Compared {len(rows)} controller/trajectory records across three FIR support witnesses, the unscaled first four seconds of the published digitized steering trace, and an admissible triangular high-rate sequence.",
        f"- The published trace peak is {reference_metadata['peak_steering_deg']:.6f} deg with maximum sampled rate {reference_metadata['max_knot_rate_deg_s']:.6f} deg/s; it is {'inside' if reference_metadata['inside_declared_polytope'] else 'outside'} the declared 2 deg / 5 deg/s family and was not clipped.",
        f"- MPC: $N_p={MPC_NP}$, $N_c={MPC_NC}$, SLSQP, preview assumes the prescribed steering is known over the horizon; Table 3 non-LTR output constraints are evaluated on 5 ms predicted substeps. Total fallback count: {fallback_count}/{N*len(all_trajectories)} MPC steps, including {family_fallback_count} on the four in-family trajectories; exact all-step median solve time: {mpc_solve_median:.6f} ms versus 0.002 ms for the archived FIR-augmented LQR arithmetic benchmark.",
        "- Hydraulic energy is actuator load energy from $|P_iQ_{L,i}|$ only; it excludes pump efficiency, supply-side losses and thermal losses. Results are finite simulated-trajectory peaks, not support-LP guarantees.",
        "- `Archived 48-point discrete LQR` remains the previously reported 0.158 bound; its gain is not retained for trajectory replay. `5 ms delay-aware feedback-only` remains the separate archived alpha=0.180, 170-plant 0.047 comparator, not a 20 ms candidate.",
        "", "Exact per-candidate and per-trajectory JSON/CSV/TeX outputs are stored beside this summary. The archived `AARB_ARTICLE_1_Submit_Files/` tree is read-only.",
    ])
    by_controller_trajectory = {(row["controller"], row["trajectory"]): row for row in rows}
    front_witness = "critical_front_ltr_witness"
    front_baseline = by_controller_trajectory[("Sampled LQR baseline", front_witness)]
    front_comparators = ["Equal-current rear-protected FIR", "20 mA balanced FIR", "20 mA rear-protected FIR", "Constrained linear MPC"]
    summary_lines.append(f"- Front-LTR witness reference: sampled-LQR actuator load energy {front_baseline['total_load_energy_J']:.3f} J and peak total hydraulic load power {front_baseline['peak_total_load_power_W']:.3f} W.")
    for controller in front_comparators:
        row = by_controller_trajectory[(controller, front_witness)]
        summary_lines.append(f"- Front-LTR witness, {controller}: load energy {row['total_load_energy_J']:.3f} J; peak total load power {row['peak_total_load_power_W']:.3f} W.")
    critical_witnesses = {"critical_front_ltr_witness", "critical_rear_ltr_witness", "critical_peak_current_witness"}
    for controller in ("Sampled LQR baseline", "Equal-current rear-protected FIR", "20 mA balanced FIR", "20 mA rear-protected FIR", "Constrained linear MPC"):
        group = [row for row in rows if row["controller"] == controller and row["trajectory"] in critical_witnesses]
        mean_energy = float(np.mean([row["total_load_energy_J"] for row in group]))
        max_power = max(row["peak_total_load_power_W"] for row in group)
        summary_lines.append(f"- Three-support-witness aggregate, {controller}: mean load energy {mean_energy:.3f} J; largest peak total load power {max_power:.3f} W.")
    (OUT / "Step1C_Summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Completed 1-C: {search['candidate_count']} candidates, {len(rows)} trajectory/controller rows, MPC fallbacks {fallback_count}", flush=True)
    print(f"MPC median online solve time: {mpc_solve_median:.6f} ms", flush=True)


if __name__ == "__main__":
    main()