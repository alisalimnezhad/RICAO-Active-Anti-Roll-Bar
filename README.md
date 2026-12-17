# Worst-Case Transient Bounds for Constrained Electrohydraulic Anti-Roll Control of Heavy Vehicles via FIR-Augmented LQR and Exact Mixed-Hold Lifting

## Overview

This repository contains the Python implementation, frozen inputs, and archived audit artifacts used to reproduce the numerical studies reported in the associated manuscript (*Results in Control and Optimization*). It preserves both the **original submission release** (ten-state electrohydraulic vehicle model, reference-response reproduction, FIR-augmented LQR synthesis, support-function upper bounds, 170-plant operating-envelope evaluation, rear-reserve redesign, sensitivity and 5-ms delay-aware studies, and the archived asymmetric Sobol stress audit) and the **post-revision package** under `After Revision/`.

The `After Revision/` directory adds:
- Disjoint 50-dimensional Owen-scrambled Sobol stress audits separating **plant-only** (183/512 at $\pm 5\%$, 234/1024 at $\pm 10\%$) and **symmetric plant/controller** perturbations (118/512 at $\pm 5\%$, 139/1024 at $\pm 10\%$), alongside projection diagnostics, mutually exclusive failure combinations, severity statistics, and rank-correlation rankings.
- Expanded controller comparators: a 1,024-candidate five-axis discrete algebraic Riccati equation (DARE) LQR grid, constrained linear MPC ($N_p = 8$, $N_c = 4$, 160-ms prescribed-steering preview, SciPy SLSQP) and clipped-LQR trajectory replays, and hydraulic actuator-load power and energy integration.
- Plant, payload, steering, initial-state, horizon, and FIR-tap diagnostics: actuator moment-arm ($\ell_a$) sweeps, longitudinal and lateral payload-CG offsets, rear-dynamics $\pm 10\%$ sensitivity, unsprung-gravity free-body sign checks, reference digitization sensitivity, lateral-acceleration coverage, physical-gain vs. normalized-tap analysis for narrower steering families, affine nonzero initial-state screens, 4–20 s near-marginal horizon truncation ($0.8 A_{p,0}$), 12-s repeated-manoeuvre replays, and re-synthesized six-location FIR tap distributions.
- Delay, hydraulic-uncertainty, speed-scheduling, observer, and nonlinear screens: constant delay mismatch (0–10 ms) and seeded latency-jitter replays for the 5-ms redesign, 64-vertex $\pm 5\%$ joint hydraulic corner screening and a conservative $\alpha = 0.90$ candidate, rear-protected speed scheduling (dense 1-km/h grid and 16 time-varying speed/error replays), steady-state discrete Kalman observer diagnostics (noise, bias, initial estimation error, and payload mismatch), and a 12-case matched linear vs. Jacobian-matched nonlinear-surrogate trajectory screen.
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
