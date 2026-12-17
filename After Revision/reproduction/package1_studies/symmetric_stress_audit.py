from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_1b_recover")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.stats import qmc, rankdata

HERE = Path(__file__).resolve().parent
AFTER = HERE.parents[1]
WORKSPACE = HERE.parents[3]
OUT = AFTER / "outputs" / "package1"
FIGURES = AFTER / "figures"
TABLES = AFTER / "tables"
V14_PATH = WORKSPACE / "Github_RICAO" / "certified_aarb_v14_combined_robustness" / "study.py"
ARCHIVE_SUMMARY = WORKSPACE / "Github_RICAO" / "certified_aarb_v14_combined_robustness" / "outputs" / "results_summary.json"
SPEC = importlib.util.spec_from_file_location("readonly_v14_study", V14_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load archived read-only study module: {V14_PATH}")
V14 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = V14
SPEC.loader.exec_module(V14)

BANKS = (
    {"name": "pm5", "label": r"$\pm5\%$", "radius": 0.05, "power": 9, "seed": 2026092705},
    {"name": "pm10", "label": r"$\pm10\%$", "radius": 0.10, "power": 10, "seed": 2026092710},
)
PROTOCOLS = ("plant_only", "symmetric")
PLANT_COORDS = (
    ("C_F", r"C_F"), ("C_R", r"C_R"), ("k_F", r"k_F"), ("k_R", r"k_R"),
    ("b_F", r"b_F"), ("b_R", r"b_R"), ("k_tF", r"k_{tF}"), ("k_tR", r"k_{tR}"),
    ("A_p", r"A_p"), ("V_t", r"V_t"), ("beta_e", r"\beta_e"),
    ("K_x", r"K_x"), ("K_P", r"K_P"), ("tau_v", r"\tau_v"), ("K_v", r"K_v"),
)
STATE_COORDS = (
    ("beta", r"\beta"), ("yaw_rate", r"r"), ("body_roll", r"\phi"), ("roll_rate", r"p"),
    ("front_unsprung_roll", r"\phi_{uF}"), ("rear_unsprung_roll", r"\phi_{uR}"),
    ("front_pressure", r"P_F"), ("front_spool", r"X_{vF}"),
    ("rear_pressure", r"P_R"), ("rear_spool", r"X_{vR}"),
)
COORDS = [("speed", r"v"), ("payload_fraction", r"\mu"), ("payload_height", r"h_p"), *PLANT_COORDS]
for axle in ("F", "R"):
    COORDS.extend((f"K_{axle}_{name}", rf"K_{{{axle},{tex}}}") for name, tex in STATE_COORDS)
for axle in ("F", "R"):
    COORDS.extend((f"f_{axle}_{tap}", rf"f_{{{axle},{tap}}}") for tap in range(6))
if len(COORDS) != 50:
    raise AssertionError(f"expected 50 disjoint coordinates, got {len(COORDS)}")
COORD_NAMES = [item[0] for item in COORDS]
COORD_TEX = [item[1] for item in COORDS]
FAILURE_ORDER = (
    "proposed_unstable", "baseline_unstable", "current_fail", "other_output_fail",
    "rear_fail", "model_assembly_failure", "support_solver_failure",
)
CURRENT_NAMES = {"front_current", "rear_current"}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def sobol_points(bank: dict) -> np.ndarray:
    return qmc.Sobol(d=50, scramble=True, seed=bank["seed"]).random_base2(m=bank["power"])


def evaluate_record(record_id: str, unit: np.ndarray, radius: float, protocol: str,
                    output_phases: int = 21, rear_phases: int = 41) -> dict:
    mapped = V14.perturbation_map(unit, radius)
    nominal_gain, nominal_fir = V14.nominal_assets()
    if protocol == "plant_only":
        proposed_gain = nominal_gain.copy()
        baseline_gain = nominal_gain.copy()
        fir = nominal_fir.copy()
        gain_factors = np.ones((2, 10))
        fir_factors = np.ones((2, 6))
    elif protocol == "symmetric":
        gain_factors = np.asarray(mapped["gain_multipliers"], dtype=float)
        fir_factors = np.asarray(mapped["fir_multipliers"], dtype=float)
        proposed_gain = nominal_gain * gain_factors
        baseline_gain = nominal_gain * gain_factors
        fir = nominal_fir * fir_factors
    else:
        raise ValueError(f"unknown protocol: {protocol}")

    record = {
        "id": record_id, "protocol": protocol, "radius": float(radius), "unit": np.asarray(unit, dtype=float).tolist(),
        "speed_kmh": mapped["speed_kmh"], "mass_fraction": mapped["mass_fraction"],
        "payload_height": mapped["payload_height"],
        "physical_overrides": {key: float(value) for key, value in mapped["overrides"].items()},
        "plant_multipliers": mapped["plant_multipliers"], "gain_multipliers": gain_factors.tolist(),
        "fir_multipliers": fir_factors.tolist(), "finite": False, "proposed_stable": False,
        "baseline_stable": False, "support_success": False, "rear_evaluated": False,
        "pass": False, "error": None, "output_phases": int(output_phases), "rear_phases": int(rear_phases),
    }
    try:
        proposed = V14.ParametricStudy(
            speed_kmh=mapped["speed_kmh"], overrides=mapped["overrides"],
            feedback_gain=proposed_gain, phases=9, label=record_id,
        )
        baseline = V14.ParametricStudy(
            speed_kmh=mapped["speed_kmh"], overrides=mapped["overrides"],
            feedback_gain=baseline_gain, phases=9, label=f"{record_id}-baseline",
        )
        record["finite"] = bool(V14.finite_study(proposed) and V14.finite_study(baseline))
        record["proposed_spectral_radius"] = float(proposed.rho_closed)
        record["baseline_spectral_radius"] = float(baseline.rho_closed)
        record["proposed_stable"] = bool(proposed.rho_closed < 1.0)
        record["baseline_stable"] = bool(baseline.rho_closed < 1.0)
        if not record["finite"]:
            record["failure_stage"] = "model_assembly_failure"
            return record
        if not record["proposed_stable"]:
            record["failure_stage"] = "proposed_unstable_short_circuit"
            return record
    except Exception as exc:
        record["failure_stage"] = "model_assembly_failure"
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record

    try:
        record.update(V14.evaluate_all_outputs(proposed, fir, output_phases))
        record["support_success"] = True
    except Exception as exc:
        record["failure_stage"] = "support_solver_failure"
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record

    outputs = record["continuous"]
    current_util = max(float(outputs[name]) for name in CURRENT_NAMES)
    other_names = [name for name in outputs if name not in ("front_LTR", "rear_LTR") and name not in CURRENT_NAMES]
    other_util = max(float(outputs[name]) for name in other_names)
    record["max_current_utilization"] = current_util
    record["max_other_output_utilization"] = other_util
    record["current_fail"] = bool(current_util > 1.0)
    record["other_output_fail"] = bool(other_util > 1.0)
    record["feasible"] = bool(record["max_utilization"] <= 1.0)

    if record["baseline_stable"]:
        try:
            rear = V14.rear_certificate(proposed, baseline, fir, rear_phases)
            record["rear_test"] = {
                "baseline_feasible_lower": rear["baseline_feasible_lower"],
                "proposed_continuous_upper": rear["proposed_continuous_upper"],
                "margin": rear["certified_margin"], "relative_margin": rear["relative_margin"],
                "relative_margin_percent": rear["relative_margin_percent"],
                "max_support_correction": rear["max_support_correction"],
            }
            record["rear_evaluated"] = True
            record["rear_pass"] = bool(rear["relative_margin"] > 0.0)
        except Exception as exc:
            record["failure_stage"] = "support_solver_failure"
            record["error"] = f"{type(exc).__name__}: {exc}"
            return record
    record["pass"] = bool(
        record["finite"] and record["proposed_stable"] and record["baseline_stable"]
        and record["support_success"] and record["feasible"] and record.get("rear_pass", False)
    )
    return record


def failure_categories(record: dict) -> tuple[str, ...]:
    failures = []
    if record.get("failure_stage") == "model_assembly_failure" or not record.get("finite", False):
        failures.append("model_assembly_failure")
    if record.get("finite") and record.get("proposed_stable") is False:
        failures.append("proposed_unstable")
    if record.get("finite") and record.get("baseline_stable") is False:
        failures.append("baseline_unstable")
    if record.get("current_fail", False):
        failures.append("current_fail")
    if record.get("other_output_fail", False):
        failures.append("other_output_fail")
    if record.get("rear_evaluated") and record.get("rear_test", {}).get("relative_margin", 0.0) <= 0.0:
        failures.append("rear_fail")
    if record.get("failure_stage") == "support_solver_failure":
        failures.append("support_solver_failure")
    return tuple(name for name in FAILURE_ORDER if name in failures)


def read_checkpoint(path: Path) -> dict[str, dict]:
    records = {}
    if not path.exists():
        return records
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"invalid checkpoint line {line_number} in {path}: {exc}") from exc
        if record["id"] in records:
            raise RuntimeError(f"duplicate record ID {record['id']} in {path}")
        records[record["id"]] = record
    return records


def run_bank(protocol: str, bank: dict, force: bool = False) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{protocol}_{bank['name']}_records.jsonl"
    if force and path.exists():
        path.unlink()
    existing = read_checkpoint(path)
    points = sobol_points(bank)
    expected = [f"{protocol}_{bank['name']}_{index:04d}" for index in range(len(points))]
    unexpected = sorted(set(existing) - set(expected))
    if unexpected:
        raise RuntimeError(f"unexpected checkpoint IDs: {unexpected[:5]}")
    missing = [index for index, record_id in enumerate(expected) if record_id not in existing]
    start = time.time()
    print(f"{protocol} {bank['name']}: {len(existing)}/{len(points)} saved; {len(missing)} to run", flush=True)
    with path.open("a", encoding="utf-8") as stream:
        for position, index in enumerate(missing, 1):
            record = evaluate_record(expected[index], points[index], bank["radius"], protocol)
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            existing[record["id"]] = record
            if position % 20 == 0 or position == len(missing):
                print(f"  {position}/{len(missing)} new; {len(existing)}/{len(points)} total; elapsed={time.time()-start:.1f}s", flush=True)
    if len(existing) != len(points):
        raise RuntimeError(f"incomplete bank {protocol}/{bank['name']}: {len(existing)}/{len(points)}")
    return [existing[record_id] for record_id in expected]


def summarize(records: list[dict]) -> dict:
    finite = [record for record in records if record.get("finite")]
    stable = [record for record in finite if record.get("proposed_stable")]
    evaluated = [record for record in stable if record.get("support_success")]
    rear = [record for record in evaluated if record.get("rear_evaluated")]
    result = {
        "sample_count": len(records), "finite_count": len(finite),
        "model_assembly_failure_count": sum("model_assembly_failure" in failure_categories(r) for r in records),
        "support_solver_failure_count": sum("support_solver_failure" in failure_categories(r) for r in records),
        "proposed_stable_count": len(stable),
        "baseline_stable_count": sum(bool(record.get("baseline_stable")) for record in finite),
        "support_success_count": len(evaluated),
        "current_fail_count": sum(bool(record.get("current_fail")) for record in evaluated),
        "other_output_fail_count": sum(bool(record.get("other_output_fail")) for record in evaluated),
        "non_ltr_feasible_count": sum(bool(record.get("feasible")) for record in evaluated),
        "rear_evaluated_count": len(rear), "rear_pass_count": sum(bool(record.get("rear_pass")) for record in rear),
        "full_pass_count": sum(bool(record.get("pass")) for record in records),
        "max_proposed_spectral_radius": float(max(record["proposed_spectral_radius"] for record in finite)),
    }
    if evaluated:
        result["worst_stable_ltr"] = float(max(record["worst_ltr"] for record in evaluated))
        result["max_non_ltr_utilization"] = float(max(record["max_utilization"] for record in evaluated))
    if rear:
        worst = min(rear, key=lambda record: record["rear_test"]["relative_margin"])
        result["minimum_rear_margin"] = float(worst["rear_test"]["relative_margin"])
        result["minimum_rear_margin_percent"] = float(worst["rear_test"]["relative_margin_percent"])
    combos = Counter(" + ".join(failure_categories(record)) if failure_categories(record) else "pass" for record in records)
    result["failure_combinations"] = dict(sorted(combos.items()))
    return result


def stats(values: list[float], worst: str) -> dict:
    array = np.asarray(values, dtype=float)
    if not array.size:
        return {"n": 0, "median": None, "p95": None, "worst_case": None}
    return {
        "n": int(array.size), "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95)),
        "worst_case": float(np.min(array) if worst == "minimum" else np.max(array)),
    }


def severity_rows(groups: dict) -> list[dict]:
    rows = []
    for (protocol, bank_name), records in groups.items():
        finite = [r for r in records if r.get("finite")]
        stable = [r for r in records if r.get("proposed_stable") and r.get("support_success")]
        rear = [r for r in stable if r.get("rear_evaluated")]
        metrics = (
            ("proposed_spectral_radius", [r["proposed_spectral_radius"] for r in finite], "maximum"),
            ("max_non_ltr_utilization", [r["max_utilization"] for r in stable], "maximum"),
            ("rear_margin_percent", [r["rear_test"]["relative_margin_percent"] for r in rear], "minimum"),
        )
        bank = next(item for item in BANKS if item["name"] == bank_name)
        for metric, values, worst in metrics:
            rows.append({"protocol": protocol, "bank": bank_name, "radius": bank["radius"], "metric": metric, **stats(values, worst)})
    return rows


def standardized_shift(values: np.ndarray, fail: np.ndarray):
    passing, failing = values[~fail], values[fail]
    if len(passing) < 2 or len(failing) < 2:
        return None
    pooled = ((len(passing)-1)*np.var(passing, ddof=1) + (len(failing)-1)*np.var(failing, ddof=1)) / (len(passing)+len(failing)-2)
    return 0.0 if pooled <= 0 else float((np.mean(failing)-np.mean(passing))/math.sqrt(pooled))


def corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def sensitivity_rows(groups: dict) -> list[dict]:
    all_rows = []
    for (protocol, bank_name), records in groups.items():
        xmat = np.asarray([record["unit"] for record in records], dtype=float)
        finite = np.asarray([record.get("finite", False) for record in records])
        rho = np.asarray([record.get("proposed_spectral_radius", np.nan) for record in records], dtype=float)
        valid_rho = finite & np.isfinite(rho)
        stable_eval = np.asarray([r.get("proposed_stable", False) and r.get("support_success", False) for r in records])
        max_non_ltr = np.asarray([r.get("max_utilization", np.nan) for r in records], dtype=float)
        current_fail_all = np.asarray([r.get("current_fail", False) for r in records], dtype=bool)
        valid_current = stable_eval & np.isfinite(max_non_ltr)
        rear_eval = np.asarray([r.get("rear_evaluated", False) for r in records])
        margins = np.asarray([r.get("rear_test", {}).get("relative_margin", np.nan) for r in records], dtype=float)
        valid_rear = rear_eval & np.isfinite(margins)
        definitions = (
            ("proposed_loop_instability", "proposed_spectral_radius", valid_rho, rho[valid_rho], rho[valid_rho] >= 1.0),
            ("current_overload", "max_non_ltr_utilization", valid_current, max_non_ltr[valid_current], current_fail_all[valid_current]),
            ("rear_margin_loss", "relative_rear_margin", valid_rear, margins[valid_rear], margins[valid_rear] <= 0.0),
        )
        for mode, metric, mask, target, failed in definitions:
            for index, (name, tex) in enumerate(COORDS):
                values = xmat[mask, index]
                all_rows.append({
                    "protocol": protocol, "bank": bank_name, "failure_mode": mode,
                    "response_metric": metric, "coordinate_index": index+1, "coordinate": f"s_{index+1}",
                    "parameter": name, "parameter_tex": tex, "spearman_rho": corr(values, target),
                    "standardized_fail_vs_pass_shift": standardized_shift(values, failed),
                    "n": len(values), "fail_count": int(failed.sum()), "pass_count": int((~failed).sum()),
                })
    return all_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if value is None else value) for key, value in row.items()})


def projection_diagnostics() -> tuple[dict, list[dict]]:
    result, pairs = {}, []
    for bank in BANKS:
        points = sobol_points(bank)
        occupancy_1d = np.array([np.histogram(points[:, j], bins=16, range=(0.0, 1.0))[0] for j in range(50)])
        ranks = np.column_stack([rankdata(points[:, j]) for j in range(50)])
        min_cells, max_cells, corrs = [], [], []
        for i in range(50):
            for j in range(i+1, 50):
                cells = np.histogram2d(points[:, i], points[:, j], bins=4, range=((0, 1), (0, 1)))[0].astype(int)
                correlation = float(np.corrcoef(ranks[:, i], ranks[:, j])[0, 1])
                min_cells.append(int(cells.min())); max_cells.append(int(cells.max())); corrs.append(correlation)
                pairs.append({"bank": bank["name"], "seed": bank["seed"], "coordinate_i": f"s_{i+1}",
                              "coordinate_j": f"s_{j+1}", "min_4x4_cell_occupancy": int(cells.min()),
                              "max_4x4_cell_occupancy": int(cells.max()), "spearman_rank_correlation": correlation})
        result[bank["name"]] = {
            "sample_count": len(points), "dimension": 50, "seed": bank["seed"],
            "one_dimensional_16_bin_min_occupancy": int(occupancy_1d.min()),
            "one_dimensional_16_bin_max_occupancy": int(occupancy_1d.max()),
            "two_dimensional_4x4_min_cell_occupancy": min(min_cells),
            "two_dimensional_4x4_max_cell_occupancy": max(max_cells),
            "max_absolute_pairwise_rank_correlation": max(abs(value) for value in corrs),
            "centered_unit_matrix_rank": int(np.linalg.matrix_rank(points-points.mean(axis=0, keepdims=True))),
            "pair_count": len(min_cells),
        }
    return result, pairs


def tex_projection(metrics: dict) -> None:
    lines = []
    for bank in BANKS:
        item = metrics[bank["name"]]
        lines.append(f"{bank['label']} & {item['sample_count']} & {item['one_dimensional_16_bin_min_occupancy']}--{item['one_dimensional_16_bin_max_occupancy']} & {item['two_dimensional_4x4_min_cell_occupancy']}--{item['two_dimensional_4x4_max_cell_occupancy']} & {item['max_absolute_pairwise_rank_correlation']:.6f} & {item['centered_unit_matrix_rank']} \\\\")
    text = r'''\begin{table}[htbp]
\centering\small
\caption{Projection diagnostics for the disjoint 50-dimensional scrambled Sobol nets. Pairwise occupancy ranges over all 1,225 coordinate pairs.}
\label{tab:supp-sobol-projections}
\begin{tabular}{lrrrrr}
\toprule
Range & $N$ & 1-D 16-bin occupancy & 2-D $4\times4$ occupancy & Max. $|\rho_s|$ & Centered rank\\
\midrule
''' + "\n".join(lines) + r'''
\bottomrule
\end{tabular}
\end{table}
'''
    (OUT / "sobol_projection_metrics.tex").write_text(text, encoding="utf-8")


def tex_gates(groups: dict) -> list[dict]:
    rows = []
    for (protocol, bank), records in groups.items():
        counts = Counter(" + ".join(failure_categories(record)) if failure_categories(record) else "pass" for record in records)
        for combination, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            rows.append({"protocol": protocol, "bank": bank, "failure_combination": combination,
                         "count": count, "sample_count": len(records)})
    write_csv(OUT / "gate_combinations.csv", rows)
    save_json(OUT / "gate_combinations.json", rows)
    tex_rows = []
    for row in rows:
        protocol = row["protocol"].replace("_", " ").title()
        band = r"$\pm5\%$" if row["bank"] == "pm5" else r"$\pm10\%$"
        combo = "Pass" if row["failure_combination"] == "pass" else row["failure_combination"].replace("_", r"\_").replace(" + ", " $+$ ")
        tex_rows.append(f"{protocol} & {band} & {combo} & {row['count']} / {row['sample_count']} \\\\")
    text = r'''\begin{table}[htbp]
\centering\scriptsize
\caption{Mutually exclusive combinations of sufficient-gate failures. Each record occurs in exactly one row; rear failure is counted only when its test was evaluated.}
\label{tab:supp-gate-combinations}
\begin{tabular}{lllr}
\toprule
Protocol & Range & Failure combination & Records\\
\midrule
''' + "\n".join(tex_rows) + r'''
\bottomrule
\end{tabular}
\end{table}
'''
    (OUT / "gate_combinations.tex").write_text(text, encoding="utf-8")
    return rows


def tex_severity(groups: dict) -> list[dict]:
    rows = []
    for (protocol, bank_name), records in groups.items():
        stable = [r for r in records if r.get("proposed_stable") and r.get("support_success")]
        rear = [r for r in stable if r.get("rear_evaluated")]
        bank = next(item for item in BANKS if item["name"] == bank_name)
        metrics = (
            ("proposed_spectral_radius", [r["proposed_spectral_radius"] for r in stable], "maximum"),
            ("max_non_ltr_utilization", [r["max_utilization"] for r in stable], "maximum"),
            ("rear_margin_percent", [r["rear_test"]["relative_margin_percent"] for r in rear], "minimum"),
        )
        for metric, values, worst in metrics:
            rows.append({"protocol": protocol, "bank": bank_name, "radius": bank["radius"], "metric": metric, **stats(values, worst)})
    write_csv(OUT / "severity_statistics.csv", rows)
    save_json(OUT / "severity_statistics.json", rows)
    labels = {"proposed_spectral_radius": r"$\rho_P$", "max_non_ltr_utilization": "Max. non-LTR utilization", "rear_margin_percent": r"Rear margin (\%)"}
    lines = []
    for row in rows:
        protocol = row["protocol"].replace("_", " ").title()
        band = r"$\pm5\%$" if row["bank"] == "pm5" else r"$\pm10\%$"
        vals = ("-- & -- & --" if row["n"] == 0 else f"{row['median']:.6g} & {row['p95']:.6g} & {row['worst_case']:.6g}")
        lines.append(f"{protocol} & {band} & {labels[row['metric']]} & {row['n']} & {vals} \\\\")
    text = r'''\begin{table}[htbp]
\centering\scriptsize
\caption{Severity among finite stable evaluated records. Worst case is the maximum for spectral radius/utilization and the minimum for rear margin.}
\label{tab:supp-severity}
\begin{tabular}{lllr rrr}
\toprule
Protocol & Range & Metric & $n$ & Median & 95th percentile & Worst case\\
\midrule
''' + "\n".join(lines) + r'''
\bottomrule
\end{tabular}
\end{table}
'''
    (OUT / "severity_statistics.tex").write_text(text, encoding="utf-8")
    return rows


def tex_sensitivity(groups: dict) -> list[dict]:
    all_rows = sensitivity_rows(groups)
    write_csv(OUT / "sensitivity_rankings.csv", all_rows)
    save_json(OUT / "sensitivity_rankings.json", all_rows)
    top = []
    for bank in BANKS:
        subset = [row for row in all_rows if row["protocol"] == "symmetric" and row["bank"] == bank["name"]]
        for mode in ("proposed_loop_instability", "current_overload", "rear_margin_loss"):
            ranked = [row for row in subset if row["failure_mode"] == mode]
            ranked.sort(key=lambda row: (-abs(row["spearman_rho"]), -abs(row["standardized_fail_vs_pass_shift"] or 0.0), row["coordinate_index"]))
            top.extend({**row, "rank": position} for position, row in enumerate(ranked[:8], 1))
    write_csv(OUT / "top_sensitivity_rankings.csv", top)
    save_json(OUT / "top_sensitivity_rankings.json", top)
    mode_labels = {
        "proposed_loop_instability": r"Proposed instability ($\rho_P$)",
        "current_overload": "Current overload / max utilization", "rear_margin_loss": "Rear-margin loss",
    }
    lines = []
    for row in top:
        band = r"$\pm5\%$" if row["bank"] == "pm5" else r"$\pm10\%$"
        rho = "--" if not np.isfinite(row["spearman_rho"]) else f"{row['spearman_rho']:.4f}"
        shift = "--" if row["standardized_fail_vs_pass_shift"] is None else f"{row['standardized_fail_vs_pass_shift']:.4f}"
        lines.append(f"{band} & {mode_labels[row['failure_mode']]} & {row['rank']} & ${row['parameter_tex']} $ & {rho} & {shift} \\\\")
    text = r'''\begin{table}[htbp]
\centering\scriptsize
\caption{Top eight symmetric-audit coordinates per response mode and uncertainty band, ranked by absolute Spearman correlation, then absolute standardized pass--fail shift. The shift is $(\bar s_{\rm fail}-\bar s_{\rm pass})/s_{\rm pooled}$.}
\label{tab:supp-sensitivity}
\begin{tabular}{llrrr r}
\toprule
Range & Failure mode & Rank & Coordinate & $\rho_s$ & Standardized shift\\
\midrule
''' + "\n".join(lines) + r'''
\bottomrule
\end{tabular}
\end{table}
'''
    (OUT / "top_sensitivity.tex").write_text(text, encoding="utf-8")
    return all_rows


def make_table15(summaries: dict) -> None:
    archive = load_json(ARCHIVE_SUMMARY)["summaries"]
    rows = []
    labels = {"plant_only": "Plant-only", "symmetric": "Symmetric"}
    for protocol in PROTOCOLS:
        for bank in BANKS:
            s = summaries[(protocol, bank["name"])]
            rows.append(f"{labels[protocol]} & {bank['label']} & {s['sample_count']} & {s['proposed_stable_count']} & {s['baseline_stable_count']} & {s['non_ltr_feasible_count']} & {s['rear_pass_count']} & {s['full_pass_count']} & {s['current_fail_count']} & {s['other_output_fail_count']} & {s['max_proposed_spectral_radius']:.4f} \\\\")
    for bank in BANKS:
        s = archive[bank["name"]]
        rows.append(f"Archived asymmetric & {bank['label']} & {s['sample_count']} & {s['proposed_stable_count']} & {s['baseline_stable_count']} & {s['feasible_count']} & {s['rear_pass_count']} & {s['full_pass_count']} & -- & -- & {s['max_spectral_radius']:.4f} \\\\")
    rows.append(r"\bottomrule")
    (TABLES / "table_combined_robustness_summary.tex").write_text("\n".join(rows)+"\n", encoding="utf-8")
    out_rows = []
    for protocol in PROTOCOLS:
        for bank in BANKS:
            out_rows.append({"protocol": protocol, "bank": bank["name"], **summaries[(protocol, bank["name"])]})
    for bank in BANKS:
        out_rows.append({"protocol": "archived_asymmetric", "bank": bank["name"], **archive[bank["name"]]})
    write_csv(OUT / "table15_combined_robustness.csv", out_rows)


def make_figure10(summaries: dict, sensitivity: list[dict]) -> None:
    archive = load_json(ARCHIVE_SUMMARY)["summaries"]
    rows = []
    for bank in BANKS:
        for protocol, label, values in (
            ("plant_only", "Plant-only", summaries[("plant_only", bank["name"])]),
            ("symmetric", "Symmetric", summaries[("symmetric", bank["name"])]),
            ("archived_asymmetric", "Archived asymmetric", archive[bank["name"]]),
        ):
            rows.append((f"{label}\n{bank['label']}", values, bank))
    gate_keys = (
        ("Proposed stable", "proposed_stable_count"), ("Baseline stable", "baseline_stable_count"),
        ("Non-LTR feasible", "non_ltr_feasible_count"), ("Rear test pass", "rear_pass_count"),
        ("Full pass", "full_pass_count"),
    )
    matrix = np.zeros((len(rows), len(gate_keys)))
    for i, (_, values, _) in enumerate(rows):
        for j, (_, key) in enumerate(gate_keys):
            count = values.get(key, values.get("feasible_count") if key == "non_ltr_feasible_count" else 0)
            matrix[i, j] = 100.0 * count / values["sample_count"]
    modes = ("proposed_loop_instability", "current_overload", "rear_margin_loss")
    sym = [row for row in sensitivity if row["protocol"] == "symmetric" and row["bank"] == "pm10"]
    by_mode = {mode: [row for row in sym if row["failure_mode"] == mode] for mode in modes}
    strongest = {}
    for mode_rows in by_mode.values():
        for row in mode_rows:
            strongest[row["parameter"]] = max(strongest.get(row["parameter"], 0.0), abs(row["spearman_rho"]))
    selected = [name for name, _ in sorted(strongest.items(), key=lambda pair: (-pair[1], COORD_NAMES.index(pair[0])))[:8]]
    labels = [f"${COORD_TEX[COORD_NAMES.index(name)]}$" for name in selected]

    plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 10.5, "legend.fontsize": 9.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.8), gridspec_kw={"width_ratios": [1.05, 1.3]}, constrained_layout=False)
    fig.subplots_adjust(left=0.21, right=0.98, top=0.88, bottom=0.34, wspace=0.50)
    image = axes[0].pcolormesh(
        np.arange(len(gate_keys)+1), np.arange(len(rows)+1), matrix,
        cmap="Greys", vmin=0, vmax=100, shading="flat", edgecolors="white", linewidth=0.25,
    )
    axes[0].set_xlim(0, len(gate_keys))
    axes[0].set_ylim(len(rows), 0)
    axes[0].set_xticks(np.arange(len(gate_keys))+0.5, [name for name, _ in gate_keys], rotation=28, ha="right")
    axes[0].set_yticks(np.arange(len(rows))+0.5, [row[0] for row in rows])
    axes[0].set_title("(a) Gate-passing fractions by protocol")
    axes[0].set_xlabel("Sufficient gate")
    axes[0].set_ylabel("Audit bank")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axes[0].text(j+0.5, i+0.5, f"{matrix[i,j]:.1f}", ha="center", va="center", fontsize=9.5,
                         color="white" if matrix[i,j] > 62 else "black")
    color_axis = axes[0].inset_axes([1.04, 0.16, 0.055, 0.70])
    grayscale = plt.get_cmap("Greys")
    for step in range(100):
        color_axis.add_patch(Rectangle(
            (0.0, float(step)), 1.0, 1.0,
            facecolor=grayscale((step+0.5)/100.0), edgecolor="none",
        ))
    color_axis.set_xlim(0.0, 1.0)
    color_axis.set_ylim(0.0, 100.0)
    color_axis.set_xticks([])
    color_axis.set_yticks([0, 20, 40, 60, 80, 100])
    color_axis.yaxis.tick_right()
    color_axis.yaxis.set_label_position("right")
    color_axis.set_ylabel("Records passing gate (%)", labelpad=3)

    ax = axes[1]
    positions = np.arange(len(selected))
    offsets = (-0.23, 0.0, 0.23)
    shades = ("0.82", "0.60", "0.38")
    hatches = ("///", "xxx", "...")
    mode_labels = (r"Proposed instability ($\rho_P$)", "Current overload", "Rear-margin loss")
    for index, mode in enumerate(modes):
        lookup = {row["parameter"]: row for row in by_mode[mode]}
        values = [lookup[name]["spearman_rho"] for name in selected]
        ax.barh(positions+offsets[index], values, height=0.21, color=shades[index], edgecolor="black",
                linewidth=0.7, hatch=hatches[index], label=mode_labels[index])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.set_xlabel(r"Spearman rank correlation $\rho_s$")
    ax.set_title(r"(b) Strongest symmetric-audit associations ($\pm10\%$)")
    ax.grid(axis="x", color="0.75", linewidth=0.5, linestyle="--")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "combined_robustness_summary.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIGURES / "combined_robustness_summary.pdf", bbox_inches="tight")
    plt.close(fig)


def refine_critical(groups: dict) -> dict:
    result = {}
    for (protocol, bank), records in groups.items():
        finite = [record for record in records if record.get("finite")]
        evaluated = [record for record in records if record.get("support_success")]
        rear = [record for record in evaluated if record.get("rear_evaluated")]
        roles = {}
        if finite:
            roles["max_spectral_radius"] = max(finite, key=lambda record: record["proposed_spectral_radius"])["id"]
        if evaluated:
            roles["worst_stable_ltr"] = max(evaluated, key=lambda record: record["worst_ltr"])["id"]
            roles["max_utilization"] = max(evaluated, key=lambda record: record["max_utilization"])["id"]
        if rear:
            roles["minimum_rear_margin"] = min(rear, key=lambda record: record["rear_test"]["relative_margin"])["id"]
        lookup = {record["id"]: record for record in records}
        refined = {}
        for record_id in sorted(set(roles.values())):
            source = lookup[record_id]
            refined[record_id] = evaluate_record(
                record_id+"_refined", np.asarray(source["unit"]), source["radius"], protocol, 41, 81,
            )
        result[f"{protocol}_{bank}"] = {"roles": roles, "records": refined}
    save_json(OUT / "critical_refinement.json", result)
    return result


def write_summary(groups: dict, summaries: dict, projections: dict, combos: list[dict],
                  severity: list[dict], sensitivity: list[dict], refinements: dict) -> None:
    payload = {
        "status": "PASS" if all(len(records) == next(2**bank["power"] for bank in BANKS if bank["name"] == bank_name)
                                and all(record.get("finite") and not record.get("error") for record in records)
                                for (protocol, bank_name), records in groups.items()) else "REVIEW",
        "protocol_definition": {
            "plant_only": "three operating coordinates and 15 plant parameters vary; both feedback gains and the FIR stay nominal",
            "symmetric": "three operating coordinates, 15 plant parameters, 20 feedback gains and 12 FIR taps vary",
            "paired_gain_mapping": "for k=19+10(i-1)+j, K^P_ij=K^L_ij=K^0_ij[1+epsilon(2s_k-1)]",
            "coordinate_partition": "s_1..s_3 operating; s_4..s_18 plant; s_19..s_38 gain; s_39..s_50 FIR",
            "unstable_short_circuit": "proposed spectral radius >=1 stores both radii and skips support LPs/output evaluation/scaling retries",
            "phase_protocol": "21 output phases, 41 rear phases; critical records refined at 41/81 phases",
        },
        "summaries": {f"{protocol}_{bank}": value for (protocol, bank), value in summaries.items()},
        "sobol_projection_metrics": projections, "gate_combinations": combos,
        "severity_statistics": severity,
        "symmetric_sensitivity_rankings": [row for row in sensitivity if row["protocol"] == "symmetric"],
        "critical_refinement_keys": list(refinements),
    }
    save_json(OUT / "audit_summary.json", payload)
    lines = [
        "# Step 1-B Audit Summary", "", f"Status: **{payload['status']}**", "",
        "Plant-only varies operating coordinates and 15 plant parameters with nominal proposed/baseline gains and FIR. Symmetric perturbations apply identical relative gain factors to the proposed and sampled-LQR baseline gains.",
        "Proposed-unstable cases retain both radii and short-circuit before support LPs. Stable proposed loops use 21 output / 41 rear phases; critical records are recomputed at 41 / 81 phases.",
        "", "## Full-pass counts", "", "| Protocol | Range | N | Full pass |", "|---|---:|---:|---:|"]
    for protocol in PROTOCOLS:
        for bank in BANKS:
            item = summaries[(protocol, bank["name"])]
            lines.append(f"| {protocol.replace('_',' ').title()} | {bank['label'].replace('$','')} | {item['sample_count']} | {item['full_pass_count']} |")
    lines += ["", "## Top sensitivity associations", "", "Top five coordinates by absolute Spearman association in the symmetric ±10% audit; these are screening associations, not causal effects.", "", "| Failure mode | Coordinate | Spearman ρ | Standardized fail–pass shift |", "|---|---|---:|---:|"]
    for mode in ("proposed_loop_instability", "current_overload", "rear_margin_loss"):
        ranked = [row for row in sensitivity if row["protocol"] == "symmetric" and row["bank"] == "pm10" and row["failure_mode"] == mode]
        ranked.sort(key=lambda row: (-abs(row["spearman_rho"]), -abs(row["standardized_fail_vs_pass_shift"] or 0.0), row["coordinate_index"]))
        for row in ranked[:5]:
            shift = "n/a" if row["standardized_fail_vs_pass_shift"] is None else f"{row['standardized_fail_vs_pass_shift']:.4f}"
            lines.append(f"| {mode.replace('_',' ')} | {row['parameter']} ({row['coordinate']}) | {row['spearman_rho']:.4f} | {shift} |")
    lines += ["", "## Sobol projection diagnostics", "", "| Range | N | 1-D 16-bin occupancy | 2-D 4×4 occupancy | Max |ρs| | Centered rank |", "|---|---:|---:|---:|---:|---:|"]
    for bank in BANKS:
        item = projections[bank["name"]]
        lines.append(f"| {bank['label'].replace('$','')} | {item['sample_count']} | {item['one_dimensional_16_bin_min_occupancy']}–{item['one_dimensional_16_bin_max_occupancy']} | {item['two_dimensional_4x4_min_cell_occupancy']}–{item['two_dimensional_4x4_max_cell_occupancy']} | {item['max_absolute_pairwise_rank_correlation']:.6f} | {item['centered_unit_matrix_rank']} |")
    lines += ["", "All per-record JSONL checkpoints, mutually exclusive gate combinations, severity statistics and full 50-coordinate rankings are retained in `outputs/package1/`.", ""]
    (OUT / "Step1B_Summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential resumable plant-only and symmetric Sobol stress audit")
    parser.add_argument("--force", action="store_true", help="discard and recompute every saved protocol/bank checkpoint")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    groups, summaries = {}, {}
    for protocol in PROTOCOLS:
        for bank in BANKS:
            records = run_bank(protocol, bank, args.force)
            groups[(protocol, bank["name"])] = records
            summaries[(protocol, bank["name"])] = summarize(records)
    if any(value["model_assembly_failure_count"] or value["support_solver_failure_count"] for value in summaries.values()):
        raise RuntimeError("model/support failures detected; inspect saved JSONL before publishing")
    projections, pairs = projection_diagnostics()
    save_json(OUT / "sobol_projection_metrics.json", projections)
    write_csv(OUT / "sobol_projection_pairs.csv", pairs)
    tex_projection(projections)
    combos = tex_gates(groups)
    severity = tex_severity(groups)
    sensitivity = tex_sensitivity(groups)
    refinements = refine_critical(groups)
    make_table15(summaries)
    make_figure10(summaries, sensitivity)
    write_summary(groups, summaries, projections, combos, severity, sensitivity, refinements)
    print(json.dumps({"status": "PASS", "summaries": {f"{p}_{b}": value for (p,b), value in summaries.items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()