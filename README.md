# Worst-Case Transient Bounds for Constrained Electrohydraulic Anti-Roll Control of Heavy Vehicles via FIR-Augmented LQR and Exact Mixed-Hold Lifting

## Overview

This repository contains the Python implementation, frozen inputs, and archived audit artifacts used to reproduce the numerical studies reported in the associated manuscript (*Results in Control and Optimization*). It preserves both the **original submission release** (ten-state electrohydraulic vehicle model, reference-response reproduction, FIR-augmented LQR synthesis, support-function upper bounds, 170-plant operating-envelope evaluation, rear-reserve redesign, sensitivity and 5-ms delay-aware studies, and the archived asymmetric Sobol stress audit) and the **post-revision package** under `After Revision/`.

The `After Revision/` directory adds:
- Disjoint 50-dimensional Owen-scrambled Sobol stress audits separating **plant-only** (183/512 at ±5%, 234/1024 at ±10%) and **symmetric plant/controller** perturbations (118/512 at ±5%, 139/1024 at ±10%), alongside projection diagnostics, mutually exclusive failure combinations, severity statistics, and rank-correlation rankings.
- Expanded controller comparators: a 1,024-candidate five-axis discrete algebraic Riccati equation (DARE) LQR grid, constrained linear MPC ($N_p = 8$, $N_c = 4$, 160-ms prescribed-steering preview, SciPy SLSQP) and clipped-LQR trajectory replays, and hydraulic actuator-load power and energy integration.
- Plant, payload, steering, initial-state, horizon, and FIR-tap diagnostics: actuator moment-arm ($\ell_a$) sweeps, longitudinal and lateral payload-CG offsets, rear-dynamics ±10% sensitivity, unsprung-gravity free-body sign checks, reference digitization sensitivity, lateral-acceleration coverage, physical-gain vs. normalized-tap analysis for narrower steering families, affine nonzero initial-state screens, 4–20 s near-marginal horizon truncation ($0.8 A_{p,0}$), 12-s repeated-manoeuvre replays, and re-synthesized six-location FIR tap distributions.
- Delay, hydraulic-uncertainty, speed-scheduling, observer, and nonlinear screens: constant delay mismatch (0–10 ms) and seeded latency-jitter replays for the 5-ms redesign, 64-vertex ±5% joint hydraulic corner screening and a conservative $\alpha = 0.90$ candidate, rear-protected speed scheduling (dense 1-km/h grid and 16 time-varying speed/error replays), steady-state discrete Kalman observer diagnostics (noise, bias, initial estimation error, and payload mismatch), and a 12-case matched linear vs. Jacobian-matched nonlinear-surrogate trajectory screen.
- Independent numerical audits: baseline witness feasibility repair, intersample second-derivative remainder verification, partial descriptor/round-off conditioning checks, and the active software/hardware environment manifest.

The principal bounds are pointwise finite-precision numerical upper-bound estimates over the declared piecewise-linear steering family and evaluated linear plant bank. They are not interval enclosures between plant parameters, outward-rounded formal proofs, nonlinear rollover guarantees, or hardware-in-the-loop (HiL) / experimental validation.

## Repository structure

```text
RICAO-Active-Anti-Roll-Bar/
├── README.md
├── requirements.txt
├── After Revision/                     # Post-revision studies, audits, outputs, tables & figures
│   ├── README_Revision.md              # Detailed revision audit log and execution notes
│   ├── baseline_sha256.txt             # SHA-256 manifest of the original submission baseline
│   ├── references.bib                  # Expanded 48-entry bibliography
│   ├── Highlights.txt
│   ├── Novelty_Statement.txt
│   ├── Graphical_Abstract.png
│   ├── reproduction/
│   │   ├── package1_studies/           # Symmetric Sobol audit; DARE, MPC & hydraulic energy
│   │   ├── package2_studies/           # Moment-arm, payload, rear-sign, steering, init, horizon, FIR
│   │   └── package3_studies/           # Delay/jitter, joint hydraulics, scheduling, observer & nonlinear
│   ├── scripts/                        # Witness-repair, remainder, round-off, projection & plot scripts
│   ├── outputs/                        # Archived JSON/CSV/TeX outputs and environment_manifest.json
│   │   ├── package1/
│   │   ├── package2/
│   │   └── package3/
│   ├── tables/csv/                     # Clean machine-readable CSV tables for the revised manuscript
│   └── figures/                        # Final publication figures (manuscript & supplement)
├── validation/                         # Model, frozen parameters, reference data, checks
├── certified_aarb_v2/                  # Nominal transient-bound reconstruction
├── certified_aarb_v3/                  # Axle fairness, current matching, multi-model study
├── certified_aarb_v4/                  # 170-plant operating-envelope study
├── certified_aarb_v5_rear_audit/       # Rear reserve, error budget, delay audits
├── certified_aarb_v8_sensitivity/      # FIR, steering, hydraulic, and delay sensitivity
├── certified_aarb_v9_delay_aware/      # 5 ms redesign and 5-case nonlinear critical-case screen
├── certified_aarb_v10_presentation/    # Complexity and claim-scope asset generation
├── certified_aarb_v14_combined_robustness/  # Archived asymmetric 1,536-record combined stress audit
├── certified_aarb_v14_release/         # Baseline audit gate
├── data/publication_tables/            # Baseline machine-readable tables
└── paper/                              # Baseline LaTeX sources and assets
```

The vehicle-hydraulic model and fixed nominal parameter set are in `validation/vehicle_model.py` and `validation/parameters.py`. Reference trajectories and steering inputs are frozen CSVs under `validation/data/`, with source notes in `validation/data/provenance.json`. Stage-specific baseline JSON/CSV records and controller coefficients remain under each study's `outputs/` directory, while all post-revision JSON/CSV/TeX records are archived under `After Revision/outputs/`.

This is a Python research-code release; no MATLAB or Simulink model is required. SciPy's `linprog(method="highs")` interface supplies the LP solver, and `scipy.optimize.minimize(..., method="SLSQP")` solves the receding-horizon constrained MPC comparator.

## Requirements

- Python 3.10 or newer.
- NumPy 2.x, SciPy 1.13 or newer (below 2.0, with HiGHS-backed `linprog`), and Matplotlib 3.8 or newer (below 4.0).
- `pandas` and `mpmath` (used by the post-revision audit and sensitivity scripts under `After Revision/`).
- `pytest` 8.x or 9.x to run the baseline regression tests.

Install the baseline dependency ranges from the repository root:

```bash
python -m pip install -r requirements.txt
```

If running the post-revision scripts under `After Revision/`, also ensure `pandas` and `mpmath` are installed:

```bash
python -m pip install pandas mpmath
```

Exact runtime versions (Python, NumPy, SciPy, Matplotlib, pdfTeX, OS, and CPU) for the revised studies are recorded in `After Revision/outputs/environment_manifest.json`. The baseline verification environment was CPython 3.13.15, NumPy 2.4.1, SciPy 1.17.0, Matplotlib 3.10.8, and pytest 9.1.1; other supported versions may produce minor floating-point differences.

## Reproduce the baseline studies

Run commands from the repository root, in the listed order. Some synthesis and full-bank steps are computationally intensive and take substantially longer than the regression tests.

### Baseline and nominal bound

```bash
python validation/run_validation.py
python certified_aarb_v2/run_reproduction.py
python certified_aarb_v2/verify_results.py
```

### Axle-wise comparisons and operating envelope

```bash
python certified_aarb_v3/run_stage3.py
python certified_aarb_v3/verify_stage3.py
python certified_aarb_v3/make_artifacts.py
python certified_aarb_v4/run_design.py
python certified_aarb_v4/run_envelope.py
python certified_aarb_v4/verify_envelope.py
python certified_aarb_v4/make_artifacts.py
```

### Rear-reserve audit, sensitivity, and delay-aware redesign

```bash
python certified_aarb_v5_rear_audit/run_error_budget.py
python certified_aarb_v5_rear_audit/run_reserve_design.py --target 0.01 --guard 0.00025
python certified_aarb_v5_rear_audit/run_reserve_design.py --target 0.02 --guard 0.00042
python certified_aarb_v5_rear_audit/run_reserve_design.py --target 0.05 --guard 0.00095
python certified_aarb_v5_rear_audit/make_reserve_comparison.py
python certified_aarb_v5_rear_audit/verify_reserve_designs.py
python certified_aarb_v8_sensitivity/run_sensitivity.py
python certified_aarb_v8_sensitivity/make_artifacts.py
python certified_aarb_v8_sensitivity/verify_sensitivity.py
python certified_aarb_v9_delay_aware/run_delay_aware.py
python certified_aarb_v9_delay_aware/run_nonlinear.py
python certified_aarb_v9_delay_aware/make_artifacts.py
python certified_aarb_v9_delay_aware/verify_delay_aware.py
python certified_aarb_v10_presentation/build_presentation.py
python certified_aarb_v10_presentation/verify_presentation.py
```

### Archived asymmetric combined stress audit (v14)

```bash
python certified_aarb_v14_combined_robustness/run_all.py --force
```

The bundled full record set is `certified_aarb_v14_combined_robustness/outputs/results.json`. Omit `--force` to resume an interrupted run.

## Post-revision studies and audits (`After Revision/`)

All post-revision results are archived under `After Revision/outputs/` so tables, coefficients, and diagnostics can be audited directly without rerunning heavy sweeps. See `After Revision/README_Revision.md` for full execution notes and workspace path prerequisites (several revision scripts import the read-only baseline modules by relative workspace paths).

### Numerical verification and projection audits

- `After Revision/scripts/audit_witness_repair.py` — verifies baseline witness feasibility repair (`outputs/witness_repair_audit.json`).
- `After Revision/scripts/audit_intersample_remainder.py` — reproduces per-output $M_y$ second-derivative envelopes and 81-phase remainders (`outputs/intersample_remainder_audit.json`).
- `After Revision/scripts/audit_descriptor_roundoff.py` — computes unscaled/scaled descriptor condition numbers and partial interval/high-precision checks (`outputs/descriptor_roundoff_audit.json`).
- `After Revision/scripts/audit_sobol_projection.py` — audits 1-D/2-D projection occupancy and rank of the disjoint 50-D scrambled Sobol nets (`outputs/sobol_projection_audit.json`).
- `After Revision/scripts/make_revision_figures.py`, `regenerate_step1a_figures.py`, and `make_graphical_abstract.py` — generate revised manuscript/supplement figures and the graphical abstract.

### Package 1: Symmetric stress audit, DARE search, constrained MPC, and hydraulic energy

- `After Revision/reproduction/package1_studies/symmetric_stress_audit.py` — runs the disjoint 50-D Owen-scrambled Sobol audits ($N = 512$ at ±5%, seed `2026092705`; $N = 1024$ at ±10%, seed `2026092710`) for both plant-only and paired symmetric plant/controller perturbations (3,072 records total). Outputs are stored in `After Revision/outputs/package1/`.
- `After Revision/reproduction/package1_studies/constrained_baselines_and_energy.py` — screens 1,024 five-axis DARE LQR candidates, replays constrained linear MPC and clipped LQR on shared trajectories, and integrates actuator-load power and energy. Supports `--reuse-trajectories` to regenerate summary tables from existing JSON records.

### Package 2: Plant, payload, steering, initial-state, horizon, and FIR-tap diagnostics

- `After Revision/reproduction/package2_studies/plant_payload_sensitivity.py` — runs actuator moment-arm ($\ell_a \in [0.40, 0.60]$ m), longitudinal/lateral payload offset, ±10% rear-dynamics, unsprung-gravity sign, and reference-digitization sensitivity screens. Outputs are in `After Revision/outputs/package2/`.
- `After Revision/reproduction/package2_studies/steering_init_horizon_fir.py` — computes lateral-acceleration coverage, narrow-amplitude (1° / 5°/s) physical-gain vs. normalized-tap witnesses, affine nonzero initial-state bounds, 4–20 s horizon growth for nominal and $0.8 A_{p,0}$ plants, 12-s repeated-manoeuvre replays, and re-synthesized six-location FIR tap distributions.

### Package 3: Delay mismatch, hydraulic uncertainty, scheduling, observer, and nonlinear screens

- `After Revision/reproduction/package3_studies/delay_hydraulic_scheduling.py` — evaluates constant delay mismatch (0–10 ms) and seeded latency-jitter replays, 64-vertex ±5% joint hydraulic corners with the conservative $\alpha = 0.90$ candidate, and rear-protected speed scheduling (dense 1-km/h grid and 16 time-varying speed/error replays). Outputs are in `After Revision/outputs/package3/`.
- `After Revision/reproduction/package3_studies/observer_and_nonlinear_validation.py` — runs the steady-state discrete Kalman observer diagnostics (six measured outputs plus steering; noiseless, noise/bias, initial-error, and 75-km/h payload-mismatch cases) and the 12-case matched linear vs. Jacobian-matched nonlinear-surrogate trajectory screen (24 controller/case pairs).

## Regression tests

Run baseline test files in separate `pytest` processes because several historical study modules share the local module name `study.py`:

```bash
for test in \
  validation/test_validation.py \
  certified_aarb_v2/test_reproduction.py \
  certified_aarb_v3/test_stage3.py \
  certified_aarb_v4/test_stage4.py \
  certified_aarb_v5_rear_audit/test_error_budget.py \
  certified_aarb_v5_rear_audit/test_reserve_designs.py \
  certified_aarb_v8_sensitivity/test_sensitivity.py \
  certified_aarb_v9_delay_aware/test_delay_aware.py \
  certified_aarb_v10_presentation/test_presentation.py \
  certified_aarb_v14_combined_robustness/test_robustness.py \
  certified_aarb_v14_release/test_release.py; do
  python -m pytest -q "$test" || exit 1
done
```

## Inspect the data

- `After Revision/tables/csv/` contains the clean CSV copies of the revised publication tables.
- `After Revision/outputs/` contains the post-revision audit manifests (`environment_manifest.json`, `witness_repair_audit.json`, `intersample_remainder_audit.json`, `descriptor_roundoff_audit.json`, `sobol_projection_audit.json`) and complete JSON/CSV/TeX outputs across `package1/`, `package2/`, and `package3/`.
- `After Revision/figures/` contains the 19 final figures used in the revised manuscript and Supplementary Material.
- `data/publication_tables/` and `validation/data/` retain the baseline tables, frozen steering input, digitized reference traces, and provenance metadata.

## Citation and license

Please cite the associated article and this repository:

> Ali Salimnezhad and Masoud Masih-Tehrani. "Worst-Case Transient Bounds for Constrained Electrohydraulic Anti-Roll Control of Heavy Vehicles via FIR-Augmented LQR and Exact Mixed-Hold Lifting." *Results in Control and Optimization*. Publication year and DOI to be added after publication.

Repository URL: <https://github.com/alisalimnezhad/RICAO-Active-Anti-Roll-Bar>

The software is released under the MIT License (where applicable in the repository). Reference-response CSVs under `validation/data/` are digitized from previously published figures; see `validation/data/provenance.json` for attribution and source details.
