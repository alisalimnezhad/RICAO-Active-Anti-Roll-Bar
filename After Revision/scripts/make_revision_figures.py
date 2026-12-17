from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "lines.markersize": 4,
    "figure.facecolor": "white",
})


def save_figure(figure, stem):
    figure.savefig(FIGURES / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    figure.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def draw_graphical_abstract():
    figure, axis = plt.subplots(figsize=(8.2, 4.1), dpi=600)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    axis.text(.5, .94, "Finite-horizon anti-roll bounds under steering and actuator limits",
              ha="center", va="center", fontsize=12.5, weight="bold")
    process = [
        (.035, "STEERING FAMILY", "Road-wheel angle ±2°\nRate limit 5°/s\n4-s horizon"),
        (.35, "CONTROLLER", "Sampled state feedback\nCausal steering FIR\n20-ms update"),
        (.665, "BOUND METHOD", "Mixed-hold lifting\nSupport LPs + time remainder\nPointwise per linear plant"),
    ]
    for left, heading, body in process:
        axis.add_patch(FancyBboxPatch(
            (left, .62), .30, .22, boxstyle="round,pad=.012", facecolor="0.97",
            edgecolor="black", linewidth=1.25,
        ))
        axis.text(left + .15, .785, heading, ha="center", va="center",
                  fontsize=10.0, weight="bold")
        axis.text(left + .15, .69, body, ha="center", va="center",
                  fontsize=9.2, linespacing=1.3)
    for start_x, end_x in ((.337, .348), (.652, .663)):
        axis.annotate("", xy=(end_x, .73), xytext=(start_x, .73),
                      arrowprops={"arrowstyle": "->", "lw": 1.15, "color": "black"})
    axis.text(.5, .51, "HEADLINE COMPARISONS", ha="center", va="center",
              fontsize=10.2, weight="bold")
    axis.add_patch(FancyBboxPatch(
        (.04, .19), .43, .28, boxstyle="round,pad=.012", facecolor="white",
        edgecolor="black", linewidth=1.4,
    ))
    axis.add_patch(FancyBboxPatch(
        (.53, .19), .43, .28, boxstyle="round,pad=.012", facecolor="0.97",
        edgecolor="black", linewidth=1.4, linestyle="--",
    ))
    axis.text(.255, .405, "MATCHED CURRENT CAPS",
              ha="center", va="center", fontsize=9.3, weight="bold")
    axis.text(.255, .295, "7.44% lower front bound\nRear one-sided comparison retained",
              ha="center", va="center", fontsize=9.0, linespacing=1.25)
    axis.text(.745, .405, "FULL 20-mA AUTHORITY\n(MORE CURRENT)",
              ha="center", va="center", fontsize=8.7, weight="bold", linespacing=1.15)
    axis.text(.745, .285, "69.67% lower balanced\nworst-axle bound",
              ha="center", va="center", fontsize=9.0, linespacing=1.25)
    axis.text(.5, .085,
              "170 evaluated linear plants; pointwise numerical evidence only.\nNo continuum, nonlinear, or experimental guarantee.",
              ha="center", va="center", fontsize=7.7, linespacing=1.2)
    figure.savefig(ROOT / "Graphical_Abstract.png", dpi=600, bbox_inches="tight", facecolor="white")
    figure.savefig(ROOT / "Graphical_Abstract.pdf", bbox_inches="tight", facecolor="white")
    figure.savefig(FIGURES / "Graphical_Abstract.png", dpi=600, bbox_inches="tight", facecolor="white")
    figure.savefig(FIGURES / "Graphical_Abstract.pdf", bbox_inches="tight", facecolor="white")
    plt.close(figure)

def draw_architecture():
    figure, axis = plt.subplots(figsize=(8.5, 3.9), dpi=600)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    axis.text(.5, .95, "OFFLINE NUMERICAL-BOUND ANALYSIS", ha="center", va="center",
              fontsize=12, weight="bold")
    boxes = [
        (.025, "Plant bank", "10-state\nlinear model"),
        (.22, "Mixed-hold lift", "FOH steering\nZOH current"),
        (.415, "Optimization", "Support LPs\nFIR exchange"),
        (.61, "Time bound", "Phase supports\nIntersample\nremainder"),
        (.805, "Artifacts", "JSON/CSV\ncoefficients"),
    ]
    for index, (left, heading, content) in enumerate(boxes):
        axis.add_patch(FancyBboxPatch(
            (left, .61), .17, .23, boxstyle="round,pad=.012",
            facecolor=("0.97" if index % 2 == 0 else "white"),
            edgecolor="black", linewidth=1.25,
        ))
        axis.text(left + .085, .785, heading, ha="center", va="center",
                  fontsize=8.4, weight="bold")
        axis.text(left + .085, .69, content, ha="center", va="center",
                  fontsize=8.2, linespacing=1.2)
        if index < len(boxes) - 1:
            axis.annotate("", xy=(left + .193, .72), xytext=(left + .173, .72),
                          arrowprops={"arrowstyle": "->", "lw": 1.1})
    axis.text(.5, .48, "ONLINE POLICY (20-ms UPDATE)", ha="center", va="center",
              fontsize=11, weight="bold")
    online = [
        (.04, "State +\nsteering"),
        (.235, "Speed\nschedule"),
        (.43, "Feedback\n+ FIR"),
        (.625, "Current\nguard"),
        (.82, "Actuators +\nvehicle"),
    ]
    for index, (left, label) in enumerate(online):
        axis.add_patch(FancyBboxPatch(
            (left, .17), .15, .19, boxstyle="round,pad=.012",
            facecolor=("0.97" if index % 2 == 0 else "white"),
            edgecolor="black", linewidth=1.2,
            linestyle=("-" if index % 2 == 0 else "--"),
        ))
        axis.text(left + .075, .265, label, ha="center", va="center", fontsize=8.2)
        if index < len(online) - 1:
            axis.annotate("", xy=(left + .174, .265), xytext=(left + .154, .265),
                          arrowprops={"arrowstyle": "->", "lw": 1.1})
    axis.text(.5, .075,
              "Nonlinear trajectories are screening evidence only.\nNumerical bounds apply pointwise to evaluated linear plants.",
              ha="center", va="center", fontsize=7.8, linespacing=1.2)
    save_figure(figure, "certification_architecture")

def draw_reference_validation():
    validation = WORKSPACE / "validation"
    output = validation / "outputs" / "time_histories.csv"
    data = validation / "data"
    histories = pd.read_csv(output)
    time = histories["time_s"].to_numpy()
    reference_names = [
        "reference_passive_Rf", "reference_passive_Rr",
        "reference_LQR" + "1_Rf", "reference_LQR" + "1_Rr",
        "reference_uf_A", "reference_ur_A",
    ]
    reference = {
        name: np.loadtxt(data / f"{name}.csv", delimiter=",", skiprows=1)
        for name in reference_names
    }
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for axle_index, axis in enumerate(axes[0]):
        suffix = "f" if axle_index == 0 else "r"
        passive_column = f"passive_R{suffix}"
        active_column = f"LQR{1}_R{suffix}"
        axis.plot(time, histories[passive_column], color="black", linestyle="-",
                  linewidth=1.7, label="Model passive")
        ref_passive = reference[f"reference_passive_R{suffix}"]
        axis.plot(ref_passive[:, 0], ref_passive[:, 1], color="0.35", linestyle="--",
                  linewidth=1.6, marker="^", markevery=12, markersize=4,
                  label="Published passive trace")
        axis.plot(time, histories[active_column], color="0.55", linestyle="-.",
                  linewidth=1.8, marker="o", markevery=250, markersize=3,
                  label="Model sampled LQR")
        ref_active = reference[f"reference_LQR{1}_R{suffix}"]
        axis.plot(ref_active[:, 0], ref_active[:, 1], color="black", linestyle=":",
                  linewidth=1.7, marker="s", markevery=10, markersize=4,
                  label="Published sampled-LQR trace")
        axis.axhline(-1.0, color="0.25", linewidth=1.0, linestyle=(0, (5, 2, 1, 2)),
                     label="LTR = −1 threshold")
        axis.set(title=("Front axle" if axle_index == 0 else "Rear axle"),
                 xlabel="Time (s)", ylabel="Load-transfer ratio", xlim=(0, 10))
        axis.grid(True, alpha=.22)
        axis.legend(loc="best", fontsize=9.2, framealpha=.95)
    for axle_index, axis in enumerate(axes[1]):
        suffix = "f" if axle_index == 0 else "r"
        model_column = f"u{suffix}_A"
        ref_name = "reference_u" + suffix + "_A"
        axis.plot(time, 1000 * histories[model_column], color="0.55", linestyle="-.",
                  linewidth=1.8, marker="o", markevery=250, markersize=3,
                  label="Model sampled LQR")
        ref_values = reference[ref_name]
        axis.plot(ref_values[:, 0], 1000 * ref_values[:, 1], color="black", linestyle=":",
                  linewidth=1.7, marker="s", markevery=12, markersize=4,
                  label="Published sampled-LQR trace")
        axis.set(title=("Front actuator" if axle_index == 0 else "Rear actuator"),
                 xlabel="Time (s)", ylabel="Actuator current (mA)", xlim=(0, 10))
        axis.grid(True, alpha=.22)
        axis.legend(loc="best", fontsize=9.5, framealpha=.95)
    save_figure(figure, "reference_validation")


def draw_envelope_summary():
    source = WORKSPACE / "certified_aarb_v4" / "outputs" / "envelope_results.json"
    verification_source = WORKSPACE / "certified_aarb_v4" / "outputs" / "envelope_verification.json"
    bank = json.loads(source.read_text())
    verification = json.loads(verification_source.read_text())
    names = ["baseline", "fixed_balanced", "fixed_rear_protected", "scheduled_balanced"]
    labels = ["Sampled LQR", "Fixed balanced", "Fixed rear-protected", "Scheduled balanced"]
    styles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "D"]
    shades = ["0.0", "0.3", "0.55", "0.75"]
    structured = [row for row in bank["rows"] if row["set"] == "structured"]
    speeds = sorted({float(row["speed_kmh"]) for row in structured})
    grouped = defaultdict(list)
    for row in structured:
        grouped[float(row["speed_kmh"])].append(row)
    figure, axes = plt.subplots(2, 2, figsize=(10, 7.4), layout="constrained")
    for name, label, linestyle, marker, shade in zip(names, labels, styles, markers, shades):
        values = [max(row[name]["worst_LTR"] for row in grouped[speed]) for speed in speeds]
        axes[0, 0].plot(speeds, values, color=shade, linestyle=linestyle,
                        marker=marker, linewidth=1.8, markersize=5, label=label)
    axes[0, 0].set(title="(a) Worst bound over structured payload cases",
                   xlabel="Speed (km/h)", ylabel="Worst-axle LTR upper-bound estimate")
    axes[0, 0].grid(True, alpha=.22)
    axes[0, 0].legend(loc="best", fontsize=9.2)

    holdout = [row for row in bank["rows"] if row["set"] == "sobol_holdout"]
    for name, label, linestyle, marker, shade in zip(names, labels, styles, markers, shades):
        sorted_values = np.sort([row[name]["worst_LTR"] for row in holdout])
        cdf = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
        axes[0, 1].plot(sorted_values, cdf, color=shade, linestyle=linestyle,
                        marker=marker, markevery=12, linewidth=1.6, markersize=3.5,
                        label=label)
    axes[0, 1].set(title="(b) Empirical distribution on 128 holdout plants",
                   xlabel="Worst-axle LTR upper-bound estimate", ylabel="Empirical fraction")
    axes[0, 1].grid(True, alpha=.22)

    rear_rows = verification["rear_rows"]
    for set_name, marker, label in (("structured", "o", "Structured plants"),
                                     ("sobol_holdout", "s", "Sobol holdout plants")):
        subset = [row for row in rear_rows if row["set"] == set_name]
        relative = [100 * row["certified_margin"] / row["baseline"]["grid_feasible_lower"]
                    for row in subset]
        axes[1, 0].scatter([row["speed_kmh"] for row in subset], relative,
                           marker=marker, facecolors="none", edgecolors="black",
                           linewidths=1.0, s=28, label=label)
    axes[1, 0].axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    axes[1, 0].set(title="(c) One-sided rear comparison",
                   xlabel="Speed (km/h)", ylabel="Computed rear margin (%)")
    axes[1, 0].grid(True, alpha=.22)
    axes[1, 0].legend(loc="best", fontsize=9.5)

    width = .18
    x_positions = np.arange(len(speeds))
    utilization_names = ["fixed_balanced", "fixed_rear_protected", "scheduled_balanced"]
    utilization_labels = ["Fixed balanced", "Fixed rear-protected", "Scheduled balanced"]
    hatches = ["///", "\\\\\\", "xx"]
    for offset_index, (name, label, hatch, shade) in enumerate(zip(
            utilization_names, utilization_labels, hatches, ["0.25", "0.5", "0.75"])):
        values = [max(row[name]["constraint_utilization"] for row in grouped[speed])
                  for speed in speeds]
        axes[1, 1].bar(x_positions + (offset_index - 1) * width, values, width,
                       color=shade, edgecolor="black", hatch=hatch, label=label)
    axes[1, 1].axhline(1.0, color="black", linestyle="--", linewidth=1.4, label="Declared limit")
    axes[1, 1].set(title="(d) Maximum normalized non-LTR utilization",
                   xlabel="Speed (km/h)", ylabel="Maximum utilization",
                   xticks=x_positions, xticklabels=[f"{speed:g}" for speed in speeds])
    axes[1, 1].grid(True, axis="y", alpha=.22)
    axes[1, 1].legend(loc="best", fontsize=9.2)
    save_figure(figure, "operating_envelope_summary")


def draw_rear_comparison():
    source = WORKSPACE / "certified_aarb_v4" / "outputs" / "envelope_verification.json"
    verification = json.loads(source.read_text())
    records = verification["rear_rows"]
    baseline = np.asarray([row["baseline"]["grid_feasible_lower"] for row in records])
    proposed = np.asarray([row["proposed"]["continuous_upper"] for row in records])
    relative = 100 * np.asarray([row["certified_margin"] for row in records]) / baseline
    minimum = float(np.min(relative))
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    axes[0].scatter(baseline, proposed, facecolors="none", edgecolors="black",
                    marker="o", s=28, linewidths=.9, label="Evaluated plant")
    limits = [min(baseline.min(), proposed.min()), max(baseline.max(), proposed.max())]
    axes[0].plot(limits, limits, color="black", linestyle="--", linewidth=1.4, label="Equality")
    axes[0].set(title="(a) Plant-wise rear comparison",
                xlabel="Sampled LQR feasible rear witness",
                ylabel="Proposed rear upper-bound estimate")
    axes[0].grid(True, alpha=.22)
    axes[0].legend(loc="best", fontsize=9.5)
    axes[1].hist(relative, bins=16, color="0.75", edgecolor="black", hatch="///")
    axes[1].axvline(minimum, color="black", linestyle="--", linewidth=1.5,
                    label=f"Minimum = {minimum:.3f}%")
    axes[1].set(title="(b) Distribution of computed margins",
                xlabel="One-sided margin relative to baseline witness (%)",
                ylabel="Plant count")
    axes[1].grid(True, axis="y", alpha=.22)
    axes[1].legend(loc="best", fontsize=9.5)
    save_figure(figure, "rear_certificate")


def main():
    draw_graphical_abstract()
    draw_architecture()
    draw_reference_validation()
    draw_envelope_summary()
    draw_rear_comparison()


if __name__ == "__main__":
    main()