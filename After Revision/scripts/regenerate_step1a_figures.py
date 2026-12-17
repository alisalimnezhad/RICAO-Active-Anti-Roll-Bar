from __future__ import annotations

import csv
import importlib.util
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "lines.markersize": 5,
})


def read_rows(name):
    with (TABLES / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(figure, stem):
    figure.savefig(FIGURES / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    figure.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def draw_nominal_comparison():
    rows = read_rows("Table_06_Nominal_axle.csv")
    labels = [row["Controller"] for row in rows]
    positions = np.arange(len(rows))
    width = 0.36
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.5), layout="constrained")
    for axis, first_key, second_key, title, ylabel, limit in (
        (axes[0], "U_F", "U_R", "Axle-wise response", "Computed LTR upper bound", None),
        (axes[1], "I_F_mA", "I_R_mA", "Peak actuator demand", "Computed peak current (mA)", 20.0),
    ):
        first = [float(row[first_key]) for row in rows]
        second = [float(row[second_key]) for row in rows]
        axis.bar(positions - width / 2, first, width, color="0.85", edgecolor="black",
                 linewidth=1.0, hatch="///", label="Front")
        axis.bar(positions + width / 2, second, width, color="0.55", edgecolor="black",
                 linewidth=1.0, hatch="xx", label="Rear")
        if limit is not None:
            axis.axhline(limit, color="black", linestyle="--", linewidth=1.3,
                         label="Declared 20-mA limit")
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xticks(positions, labels, rotation=12, ha="right")
        axis.grid(True, axis="y", alpha=0.25)
        axis.legend(frameon=False)
    save(figure, "nominal_fairness")


def draw_fir_horizon_screen():
    rows = read_rows("Table_12_Sensitivity_to.csv")
    fir = [row for row in rows if row["Study"] == "FIR"]
    horizon = [row for row in rows if row["Study"] == "Horizon"]
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), layout="constrained")
    taps = np.asarray([float(row["Value"]) for row in fir])
    front = np.asarray([float(row["Worst front"]) for row in fir])
    utilization = np.asarray([float(row["Max utilization"]) for row in fir])
    axes[0].plot(taps, front, color="black", linestyle="-", marker="o", linewidth=1.8,
                 label="Worst front LTR upper bound")
    axes[0].set_xlabel("Retained FIR taps per channel")
    axes[0].set_ylabel("Computed LTR upper bound")
    secondary = axes[0].twinx()
    secondary.plot(taps, utilization, color="0.35", linestyle="--", marker="s", linewidth=1.6,
                   label="Maximum normalized utilization")
    secondary.axhline(1.0, color="0.55", linestyle=":", linewidth=1.3)
    secondary.set_ylabel("Maximum normalized utilization")
    handles = axes[0].get_lines() + secondary.get_lines()[:1]
    axes[0].legend(handles, [handle.get_label() for handle in handles], frameon=False, loc="best")
    axes[0].grid(True, alpha=0.25)
    horizons = np.asarray([float(row["Value"]) for row in horizon])
    horizon_front = np.asarray([float(row["Worst front"]) for row in horizon])
    axes[1].plot(horizons, horizon_front, color="black", linestyle="-.", marker="D", linewidth=1.8)
    axes[1].set_title("Horizon screen")
    axes[1].set_xlabel("Analysis horizon (s)")
    axes[1].set_ylabel("Computed LTR upper bound")
    axes[1].grid(True, alpha=0.25)
    save(figure, "fixed_sensitivity_summary")


def draw_rear_reserve_tradeoff():
    rows = read_rows("Table_11_Rear_reserve_.csv")
    x_values = np.asarray([float(row["Cost_percent"]) for row in rows])
    y_values = np.asarray([float(row["Achieved_percent"]) for row in rows])
    labels = [row["Controller"] for row in rows]
    markers = ["o", "s", "^", "D"]
    figure, axis = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    axis.plot(x_values, y_values, color="0.35", linestyle="--", linewidth=1.3, zorder=1)
    for x_value, y_value, label, marker in zip(x_values, y_values, labels, markers):
        axis.scatter([x_value], [y_value], marker=marker, s=68, facecolors="white",
                     edgecolors="black", linewidths=1.2, zorder=2)
        axis.annotate(label, (x_value, y_value), xytext=(6, 5), textcoords="offset points",
                      fontsize=9.5)
    axis.set_xlabel("Relative front-bound cost (%)")
    axis.set_ylabel("Computed minimum rear margin (%)")
    axis.set_title("Rear-reserve redesign summary")
    axis.grid(True, alpha=0.25)
    save(figure, "rear_reserve_tradeoff")


def draw_delay_aware_comparison():
    summary = (TABLES / "delay_aware_summary.tex").read_text()
    radius_match = re.search(r"Maximum spectral radius\s*&\s*([0-9.]+)\s*&\s*([0-9.]+)", summary)
    assert radius_match, "archived maximum-radius row not found"
    fixed_radius, redesigned_radius = map(float, radius_match.groups())
    rows = read_rows("Table_18b_Controller_.csv")
    performance = {row["Controller"]: float(row["Worst LTR"]) for row in rows}
    baseline_bound = performance["Selected 5% reserve"]
    redesign_bound = performance["5 ms delay-aware"]
    manuscript = (ROOT / "Worst-Case Transient Bounds for Constrained Electrohydraulic Anti-Roll Control of Heavy Vehicles via FIR-Augmented LQR and Exact Mixed-Hold Lifting_Revised_Clean.tex").read_text()
    alpha_match = re.search(r"selects\s*\$\\alpha=([0-9.]+)\$", manuscript)
    assert alpha_match, "archived selected gain scale not found"
    selected_alpha = float(alpha_match.group(1))
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.3), layout="constrained")
    axes[0].scatter([1.0, selected_alpha], [fixed_radius, redesigned_radius],
                    marker="o", facecolors=["0.8", "white"], edgecolors="black",
                    linewidths=1.3, s=72, zorder=3)
    axes[0].annotate("Unscaled fixed gain", (1.0, fixed_radius), xytext=(-8, 7),
                     textcoords="offset points", ha="right", fontsize=9.2)
    axes[0].annotate("Selected redesign", (selected_alpha, redesigned_radius), xytext=(7, 6),
                     textcoords="offset points", fontsize=9.2)
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1.3, label="Schur boundary")
    axes[0].set_xlabel(r"Sampled LQR baseline gain scale $\alpha$")
    axes[0].set_ylabel("Maximum sampled spectral radius")
    axes[0].set_ylim(0.9, max(1.28, fixed_radius + 0.06))
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(frameon=False, loc="best")
    axes[0].set_title("Archived delay comparison")
    bars = axes[1].bar([0, 1], [baseline_bound, redesign_bound], width=0.58,
                       color=["0.82", "0.55"], edgecolor="black", linewidth=1.1,
                       hatch=["///", "xx"])
    axes[1].set_xticks([0, 1], ["20-ms reserve\ncontroller", "5-ms delay-aware\nredesign"])
    axes[1].set_ylabel("Computed worst-axle LTR upper bound")
    axes[1].set_title("Pointwise bank maxima")
    axes[1].grid(True, axis="y", alpha=0.25)
    for bar, value in zip(bars, [baseline_bound, redesign_bound]):
        axes[1].annotate(f"{value:.3f}", (bar.get_x() + bar.get_width() / 2, value),
                         xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9.5)
    save(figure, "delay_aware_design")


def draw_nonlinear_screen():
    rows = read_rows("Table_17_Critical_case.csv")
    labels = [row["Case"] for row in rows]
    positions = np.arange(len(rows))
    width = 0.36
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.5), layout="constrained", sharey=True)
    for axis, linear_key, nonlinear_key, title in (
        (axes[0], "Linear R_F", "Nonlinear R_F", "Front axle"),
        (axes[1], "Linear R_R", "Nonlinear R_R", "Rear axle"),
    ):
        linear = [float(row[linear_key]) for row in rows]
        nonlinear = [float(row[nonlinear_key]) for row in rows]
        first = axis.bar(positions - width / 2, linear, width, color="0.82", edgecolor="black",
                         hatch="///", label="Linear model")
        second = axis.bar(positions + width / 2, nonlinear, width, color="0.55", edgecolor="black",
                          hatch="xx", label="Nonlinear surrogate")
        axis.bar_label(first, fmt="%.3f", padding=2, fontsize=8.5)
        axis.bar_label(second, fmt="%.3f", padding=2, fontsize=8.5)
        axis.set_title(title)
        axis.set_xticks(positions, labels, rotation=12, ha="right")
        axis.grid(True, axis="y", alpha=0.25)
        axis.legend(frameon=False)
    axes[0].set_ylabel("Computed peak LTR")
    save(figure, "nonlinear_critical_cases")


def draw_operating_envelope():
    source = ROOT / "scripts" / "make_revision_figures.py"
    spec = importlib.util.spec_from_file_location("archived_revision_figure_source", source)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    module.draw_envelope_summary()


def main():
    draw_nominal_comparison()
    draw_operating_envelope()
    draw_fir_horizon_screen()
    draw_rear_reserve_tradeoff()
    draw_delay_aware_comparison()
    draw_nonlinear_screen()


if __name__ == "__main__":
    main()