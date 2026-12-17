# Step 2-B Summary

Status: Completed focused finite linear-model studies. Results are pointwise diagnostics, not continuous-parameter, nonlinear, experimental, or hardware guarantees.

## Steering Family
- At 18:1--22:1 assumed steering ratio, 2 deg road-wheel angle and 5 deg/s rate map to 36--44 deg and 90--110 deg/s steering-wheel angle/rate.
- Across 50--75 km/h, steady-state peak lateral acceleration is 1.8642--4.0243 m/s^2 (0.1900--0.4102 g). Transient bounds span 1.9989--4.1513 m/s^2 for sampled LQR and 2.1714--4.3343 m/s^2 for fixed FIR.
- At 70 km/h, 3 deg amplitude triggers front tyre-slip utilization 1.107; 7.5 deg/s rate yields 28.525 mA peak FIR current and 1.426 maximum non-LTR utilization.

## Witness and Initial-State Results
- The 1 deg/5 deg/s witness uses eta=0.10, rear bound 0.021473, baseline feasible lower witness 0.009089, and one-sided margin -136.25%; its same-witness rear output is -0.003143 for LQR versus 0.021428 for FIR. Complete knot vectors are in `narrow_amplitude_witnesses.json`.
- The 41-phase zero-state reference is U_F=0.054645, U_R=0.019530, and 19.381 mA. At 0.5/1 deg cornering starts the five-phase-plus-remainder front/rear estimates are (0.098465, 0.099040) and (0.156119, 0.162159); peak current is 24.240 and 45.893 mA.
- The symmetric roll/pressure box gives front/rear bounds (0.106420, 0.161233) and 209.793 mA peak current. Affine free-response terms and mA conversions are separately recorded in JSON/CSV/TeX.

## Horizon and FIR Results
- At 50 km/h, nominal-area rho=0.890993069; 4-to-20 s bounds are (0.038033, 0.035631) to (0.038032, 0.035630). For 0.8 A_p, rho=0.999238204, tau_1/e=26.24 s, bounds grow from (0.086202, 0.099659) at 4 s to (0.173499, 0.216878) at 20 s, while current increases 213.59 to 787.05 mA.
- Four re-synthesized tap banks (six locations per channel, 12 total coefficients) give front bounds 0.052146--0.109309, rear bounds 0.019644--0.019651, rear margins 4.163--4.198%, and maximum utilization no greater than 0.985005. Archived order sensitivity is direct truncation without retuning.
- Three-cycle 12-s maneuver replay: fixed FIR peaks are R_F=0.054568, R_R=0.019223, and 6.111 mA; this is trajectory evidence only.

## Build and Preservation
- Clean manuscript: 25 pages, 6,852,374 bytes. Clean supplement: 32 pages, 822,616 bytes. Final passes contain no fatal errors or unresolved citations/references; inherited supplementary longtable split diagnostics remain nonfatal.
- Baseline manifest: 63/63 SHA-256 entries pass. Build transcripts and hash verification are retained in `outputs/package2/`.
- The 600-DPI grayscale PNG and vector PDF are `figures/package2b_init_horizon_fir.png` and `.pdf`.
- The focused study run took 177.79 s; the affine initial-state table was subsequently refreshed to add exact affine terms and current bounds in mA.