# Step 1-B Audit Summary

Status: **PASS**

Plant-only varies operating coordinates and 15 plant parameters with nominal proposed/baseline gains and FIR. Symmetric perturbations apply identical relative gain factors to the proposed and sampled-LQR baseline gains.
Proposed-unstable cases retain both radii and short-circuit before support LPs. Stable proposed loops use 21 output / 41 rear phases; critical records are recomputed at 41 / 81 phases.

## Full-pass counts

| Protocol | Range | N | Full pass |
|---|---:|---:|---:|
| Plant Only | \pm5\% | 512 | 183 |
| Plant Only | \pm10\% | 1024 | 234 |
| Symmetric | \pm5\% | 512 | 118 |
| Symmetric | \pm10\% | 1024 | 139 |

## Top sensitivity associations

Top five coordinates by absolute Spearman association in the symmetric ±10% audit; these are screening associations, not causal effects.

| Failure mode | Coordinate | Spearman ρ | Standardized fail–pass shift |
|---|---|---:|---:|
| proposed loop instability | K_v (s_18) | 0.5494 | 1.3006 |
| proposed loop instability | tau_v (s_17) | -0.4722 | -1.0940 |
| proposed loop instability | K_R_rear_spool (s_38) | 0.2173 | 0.4310 |
| proposed loop instability | K_F_front_spool (s_26) | 0.1834 | 0.3006 |
| proposed loop instability | K_x (s_15) | 0.1594 | 0.2585 |
| current overload | V_t (s_13) | -0.3478 | -0.7346 |
| current overload | beta_e (s_14) | 0.3366 | 0.6550 |
| current overload | K_x (s_15) | 0.3288 | 0.6494 |
| current overload | K_F_front_pressure (s_25) | 0.2186 | 0.4432 |
| current overload | K_v (s_18) | 0.1780 | 0.2303 |
| rear margin loss | A_p (s_12) | -0.4734 | 0.9302 |
| rear margin loss | K_R_rear_pressure (s_37) | 0.3864 | -0.6346 |
| rear margin loss | f_R_0 (s_45) | -0.3025 | 0.7277 |
| rear margin loss | speed (s_1) | -0.2261 | 0.3011 |
| rear margin loss | f_R_1 (s_46) | 0.2028 | -0.3639 |

## Sobol projection diagnostics

| Range | N | 1-D 16-bin occupancy | 2-D 4×4 occupancy | Max |ρs| | Centered rank |
|---|---:|---:|---:|---:|---:|
| \pm5\% | 512 | 32–32 | 0–64 | 0.187501 | 50 |
| \pm10\% | 1024 | 64–64 | 64–64 | 0.093750 | 50 |

All per-record JSONL checkpoints, mutually exclusive gate combinations, severity statistics and full 50-coordinate rankings are retained in `outputs/package1/`.