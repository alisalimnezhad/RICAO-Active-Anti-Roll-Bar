from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)
ARCHIVE = WORKSPACE / "certified_aarb_v5_rear_audit" / "outputs" / "error_budget" / "error_budget.json"


def load_v4():
    module_path = WORKSPACE / "certified_aarb_v4" / "study.py"
    spec = importlib.util.spec_from_file_location("roundoff_v4_study", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def iv(value):
    return mp.iv.mpf(float(value))


def iv_matrix(array):
    array = np.asarray(array)
    return mp.iv.matrix([[iv(value) for value in row] for row in array])


def endpoints(value):
    return {"lower": float(value.a), "upper": float(value.b), "width": float(value.delta)}


def exact_sum(values):
    total = mp.iv.mpf(0)
    for value in values:
        total += value
    return total


def interval_support(study, vector):
    vector = np.asarray(vector, dtype=float)
    result = linprog(
        -vector,
        A_ub=study.Aw,
        b_ub=study.bw,
        bounds=[(-1.0, 1.0)] * study.n,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    dual = np.minimum(np.asarray(result.ineqlin.marginals, dtype=float), 0.0)
    a = iv_matrix(study.Aw)
    g = [iv(value) for value in vector]
    y = [iv(value) for value in dual]
    rhs = [mp.iv.mpf("0.05") for _ in range(study.Aw.shape[0])]
    residual = []
    for column in range(study.n):
        products = [a[row, column] * y[row] for row in range(study.Aw.shape[0])]
        residual.append(-g[column] - exact_sum(products))
    bty = exact_sum(rhs[row] * y[row] for row in range(len(y)))
    correction = exact_sum(abs(value) for value in residual)
    upper = -bty + correction
    return upper, dual, residual, bty, correction


def max_interval_width(matrix):
    return max(float(matrix[i, j].delta) for i in range(matrix.rows) for j in range(matrix.cols))


def matrix_contains_float(matrix, values):
    values = np.asarray(values, dtype=float)
    return all(
        float(matrix[i, j].a) <= values[i, j] <= float(matrix[i, j].b)
        for i in range(values.shape[0]) for j in range(values.shape[1])
    )


def max_interval_deviation(matrix, values):
    values = np.asarray(values, dtype=float)
    return max(
        max(abs(values[row_index, column_index] - float(matrix[row_index, column_index].a)),
            abs(values[row_index, column_index] - float(matrix[row_index, column_index].b)))
        for row_index in range(values.shape[0])
        for column_index in range(values.shape[1])
    )

def gamma_bound(operations: int, epsilon: float, absolute_sum: float) -> float:
    product = operations * epsilon
    return (product / (1.0 - product)) * absolute_sum if product < 1.0 else float("inf")


def repair_witness(witness, rate_step=0.05):
    repaired = np.clip(np.asarray(witness, dtype=float), -1.0, 1.0)
    step = float(np.max(np.abs(np.diff(repaired))))
    scale = min(1.0, rate_step / step) if step else 1.0
    scale *= 1.0 - 128.0 * np.finfo(float).eps
    repaired = np.clip(witness, -1.0, 1.0) * scale
    for _ in range(8):
        if np.max(np.abs(repaired)) <= 1.0 and np.max(np.abs(np.diff(repaired))) <= rate_step:
            return repaired
        scale *= 1.0 - 128.0 * np.finfo(float).eps
        repaired = np.clip(witness, -1.0, 1.0) * scale
    raise RuntimeError("witness repair failed")


def main() -> None:
    mp.iv.dps = 50
    v4 = load_v4()
    archive = json.loads(ARCHIVE.read_text())
    point = archive["limiting_point"]
    gain = v4.ParametricStudy(speed_kmh=70.0).K.copy()
    study = v4.study_at(
        point["speed_kmh"], point["mass_fraction"], point["payload_height"],
        gain, phases=9, label="limiting rear-margin plant",
    )
    mesh = archive["meshes"]["81"]
    model = study.model
    e = np.asarray(model["E"], dtype=float)
    f = np.asarray(model["F"], dtype=float)
    hmat = np.asarray(model["H"], dtype=float)
    gmat = np.asarray(model["G"], dtype=float)
    e_iv, f_iv = iv_matrix(e), iv_matrix(f)
    h_iv, g_iv = iv_matrix(hmat), iv_matrix(gmat)
    a_iv = (e_iv ** -1) * f_iv
    b_iv = (e_iv ** -1) * h_iv
    d_iv = (e_iv ** -1) * g_iv
    descriptor_reconstruction = {
        "A_contains_numpy_solve": matrix_contains_float(a_iv, study.A),
        "B_contains_numpy_solve": matrix_contains_float(b_iv, study.B),
        "D_contains_numpy_solve": matrix_contains_float(d_iv, study.D),
        "A_max_interval_width": max_interval_width(a_iv),
        "B_max_interval_width": max_interval_width(b_iv),
        "D_max_interval_width": max_interval_width(d_iv),
    }

    n, m = study.B.shape
    lifted_iv = mp.iv.matrix(n + m + 2)
    for row in range(n):
        for col in range(n):
            lifted_iv[row, col] = a_iv[row, col]
        for col in range(m):
            lifted_iv[row, n + col] = b_iv[row, col]
        lifted_iv[row, n + m] = d_iv[row, 0]
    lifted_iv[n + m, n + m + 1] = mp.iv.mpf(1)
    lifted_float = np.zeros((n + m + 2, n + m + 2))
    lifted_float[:n, :n] = study.A
    lifted_float[:n, n:n + m] = study.B
    lifted_float[:n, n + m] = study.D[:, 0]
    lifted_float[n + m, n + m + 1] = 1.0
    hold = float(study.h)
    exp_iv = mp.iv.expm(lifted_iv * iv(hold))
    exp_float = expm(lifted_float * hold)
    exp_encloses_double = matrix_contains_float(exp_iv, exp_float)

    scale = np.asarray(v4.base.STATE_SCALE, dtype=float)
    i0 = float(v4.base.I0)
    sinv, state_scale = np.diag(1.0 / scale), np.diag(scale)
    j_float = np.zeros((14, 14))
    j_float[:10, :10] = sinv @ study.A @ state_scale
    j_float[:10, 10:12] = sinv @ study.B * i0
    j_float[:10, 12] = sinv @ study.D[:, 0]
    j_float[12, 13] = 1.0
    j_iv = mp.iv.matrix(14)
    for row in range(10):
        for col in range(10):
            j_iv[row, col] = sum(
                (iv(1.0 / scale[row]) * a_iv[row, col] * iv(scale[col]),),
                mp.iv.mpf(0),
            )
        for col in range(2):
            j_iv[row, 10 + col] = iv(1.0 / scale[row]) * b_iv[row, col] * iv(i0)
        j_iv[row, 12] = iv(1.0 / scale[row]) * d_iv[row, 0]
    j_iv[12, 13] = mp.iv.mpf(1)
    abs_j_iv = mp.iv.matrix([[abs(j_iv[i, j]) for j in range(14)] for i in range(14)])
    exp_abs_j_iv = mp.iv.expm(abs_j_iv * iv(hold))
    c_aug_iv = mp.iv.matrix(16, 14)
    c = np.asarray(study.C, dtype=float)
    du = np.asarray(study.Du, dtype=float)
    dd = np.asarray(study.Ddelta, dtype=float)
    for row in range(16):
        for col in range(10):
            c_aug_iv[row, col] = iv(c[row, col]) * iv(scale[col])
        for col in range(2):
            c_aug_iv[row, 10 + col] = iv(du[row, col]) * iv(i0)
        c_aug_iv[row, 12] = iv(dd[row])

    coefficients = np.loadtxt(
        WORKSPACE / "certified_aarb_v4" / "outputs" / "fixed_rear_protected_coefficients.csv",
        delimiter=",",
    ).reshape(2, 6).reshape(-1)
    x_maps, u_maps = study._start_maps
    x_combined = x_maps[0] + np.einsum("q, qan->an", coefficients, x_maps[1:])
    u_combined = u_maps[0] + np.einsum("q, qan->an", coefficients, u_maps[1:])
    vbar_iv = []
    for index, row in enumerate(x_combined):
        upper, *_ = interval_support(study, row)
        vbar_iv.append(upper / iv(scale[index]))
    for index, row in enumerate(u_combined):
        upper, *_ = interval_support(study, row)
        vbar_iv.append(upper / iv(i0))
    vbar_iv.extend([mp.iv.mpf(str(np.deg2rad(2.0))), mp.iv.mpf(str(np.deg2rad(5.0)))])
    envelope_iv = exp_abs_j_iv * mp.iv.matrix(vbar_iv)
    j_squared_iv = j_iv * j_iv
    c_j2_iv = c_aug_iv * j_squared_iv
    abs_c_j2_iv = mp.iv.matrix([[abs(c_j2_iv[i, j]) for j in range(14)] for i in range(16)])
    second_iv = abs_c_j2_iv * envelope_iv
    spacing_iv = mp.iv.mpf("0.00025")
    remainder_iv = [second_iv[i] * spacing_iv * spacing_iv / 8 for i in range(16)]
    rear_remainder = remainder_iv[1]

    support_vector = np.asarray(mesh["proposed"]["corrected_active_vector"], dtype=float)
    support_upper_iv, dual, residual_iv, bty_iv, residual_l1_iv = interval_support(study, support_vector)
    support_result = linprog(
        -support_vector, A_ub=study.Aw, b_ub=study.bw,
        bounds=[(-1.0, 1.0)] * study.n, method="highs",
    )
    dual = np.minimum(np.asarray(support_result.ineqlin.marginals, dtype=float), 0.0)
    residual_float = -support_vector - study.Aw.T @ dual
    bty_float = float(np.dot(study.bw, dual))
    residual_l1_float = float(np.sum(np.abs(residual_float)))
    bty_abs_sum = float(np.sum(np.abs(study.bw * dual)))
    bty_error_bound = gamma_bound(2 * len(dual), np.finfo(float).eps, bty_abs_sum)
    residual_dot_abs_sum = np.abs(study.Aw).T @ np.abs(dual)
    residual_row_abs = np.abs(support_vector) + residual_dot_abs_sum
    residual_error_bound = float(
        sum(gamma_bound(2 * len(dual) + 2, np.finfo(float).eps, value)
            for value in residual_row_abs)
        + gamma_bound(2 * study.n, np.finfo(float).eps, float(np.sum(np.abs(residual_float))))
    )

    baseline_record = mesh["baseline"]
    raw_witness = np.asarray(baseline_record["primal_active_witness"], dtype=float)
    repaired_witness = repair_witness(raw_witness)
    baseline_vector = np.asarray(baseline_record["primal_active_vector"], dtype=float)
    witness_intervals = [iv(value) for value in repaired_witness]
    exact_rate = mp.iv.mpf(1) / 20
    box_slacks = [mp.iv.mpf(1) - abs(value) for value in witness_intervals]
    rate_slacks = [exact_rate - abs(witness_intervals[k] - witness_intervals[k - 1])
                   for k in range(1, len(witness_intervals))]
    witness_feasible_interval = all(float(item.a) >= 0.0 for item in box_slacks + rate_slacks)
    baseline_lower_iv = exact_sum(
        iv(value) * w for value, w in zip(baseline_vector, witness_intervals)
    )
    margin_iv = baseline_lower_iv - support_upper_iv - rear_remainder
    margin_lower = float(margin_iv.a)

    eps = np.finfo(float).eps
    exp_abs = np.abs(j_float)
    exp_abs_float = expm(exp_abs * hold)
    exp_high_precision = mp.expm(mp.matrix([[mp.mpf(float(value)) for value in row] for row in lifted_float * hold]))
    exp_high_precision_difference = max(
        abs(float(exp_high_precision[i, j]) - exp_float[i, j])
        for i in range(exp_float.shape[0]) for j in range(exp_float.shape[1])
    )

    exp_relative_difference = exp_high_precision_difference / max(float(np.linalg.norm(exp_float, ord=np.inf)), np.finfo(float).tiny)
    row_scales_for_report = np.maximum(np.max(np.abs(e), axis=1), np.finfo(float).tiny)
    scaled_e_for_report = np.diag(1.0 / row_scales_for_report) @ e @ state_scale
    result = {
        "status": "PARTIAL",
        "scope": "directed-rounding checks for the limiting rounded model, support arithmetic, repaired witness, and interval exponential; not an end-to-end proof for model assembly, generated lifted-map errors, or physical parameter uncertainty",
        "limiting_plant": point,
        "interval_precision_decimal_digits": mp.iv.dps,
        "descriptor_E_condition_number_2": float(np.linalg.cond(np.asarray(model["E"]), 2)),
        "descriptor_E_condition_number_infinity": float(np.linalg.cond(np.asarray(model["E"]), np.inf)),
        "descriptor_E_state_and_row_scaled_condition_number_2": float(np.linalg.cond(scaled_e_for_report, 2)),
        "descriptor_E_state_and_row_scaled_condition_number_infinity": float(np.linalg.cond(scaled_e_for_report, np.inf)),
        "descriptor_solve_relative_infinity_residual": float(np.linalg.norm(e @ study.A - f, np.inf) / np.linalg.norm(f, np.inf)),
        "descriptor_solve_A_relative_forward_deviation_from_interval": max_interval_deviation(a_iv, study.A) / max(float(np.max(np.abs(study.A))), np.finfo(float).tiny),
        "descriptor_solve_interval_check": descriptor_reconstruction,
        "foh_zoh_exponential_interval_encloses_scipy_result": bool(exp_encloses_double),
        "foh_zoh_exponential_max_interval_entry_width": max_interval_width(exp_iv),
        "foh_zoh_exponential_max_difference_mpmath_high_precision_vs_scipy": exp_high_precision_difference,
        "foh_zoh_exponential_relative_infinity_error_mpmath_vs_scipy": exp_relative_difference,
        "held_interval_s": hold,
        "intersample_exp_abs_J_interval_max_entry_width": max_interval_width(exp_abs_j_iv),
        "intersample_J_infinity_norm_per_s": float(np.linalg.norm(j_float, ord=np.inf)),
        "support_roundoff": {
            "bTy_float": bty_float,
            "bTy_interval": endpoints(bty_iv),
            "bTy_gamma_bound": bty_error_bound,
            "residual_l1_float": residual_l1_float,
            "residual_l1_interval": endpoints(residual_l1_iv),
            "residual_gamma_bound": residual_error_bound,
            "corrected_support_upper_interval": endpoints(support_upper_iv),
            "archived_corrected_support_upper": mesh["proposed"]["grid_corrected_upper"],
        },
        "repaired_witness": {
            "exact_polytope_feasible_under_interval_check": bool(witness_feasible_interval),
            "baseline_lower_interval": endpoints(baseline_lower_iv),
            "repaired_witness_value": float(baseline_record["grid_feasible_lower"]),
        },
        "intersample_rear_output": {
            "M_y_interval": endpoints(second_iv[1]),
            "remainder_interval": endpoints(rear_remainder),
            "archived_remainder": float(archive["meshes"]["81"]["proposed"]["intersample_correction"]),
        },
        "one_sided_rear_margin_interval": endpoints(margin_iv),
        "one_sided_rear_margin_lower_positive": bool(margin_lower > 0.0),
        "limitations": [
            "mpmath interval operations enclose arithmetic on the represented inputs, not uncertainty or prior rounding in physical-parameter assembly",
            "support LP map rows are archived binary64 lifted maps; their full construction-error enclosure is not included",
            "vbar interval bounds use those rounded maps and do not prove the original matrix-exponential recurrence was outward rounded",
            "no nonlinear plant, observer, sampling jitter, or intermediate-parameter enclosure is included",
        ],
    }
    (OUTPUTS / "descriptor_roundoff_audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()