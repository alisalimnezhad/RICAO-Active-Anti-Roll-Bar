# Step 1-C Summary

Status: **COMPLETED; sampled linear-model diagnostics only**

Systematic discrete-time LQR: 1024 independent five-axis weight combinations using SciPy `solve_discrete_are`; 1024 are Schur-stable. Five-phase support-LP screening is followed by 41/81-phase checks of the ranked shortlist.

## Best verified designs

- `matched_balanced`: candidate 177, weights [0.1, 10.0, 100.0, 0.1, 1.0]; $U_F=0.12131939$, $U_R=0.07314618$, worst axle 0.12131939; rear comparison `False`.
- `matched_rear_protected`: candidate 1012, weights [100.0, 100.0, 100.0, 1.0, 0.1]; $U_F=0.26909809$, $U_R=0.01743152$, worst axle 0.26909809; rear comparison `True`.
- `full_balanced`: candidate 177, weights [0.1, 10.0, 100.0, 0.1, 1.0]; $U_F=0.12131939$, $U_R=0.07314618$, worst axle 0.12131939; rear comparison `False`.
- `full_rear_protected`: candidate 1012, weights [100.0, 100.0, 100.0, 1.0, 0.1]; $U_F=0.26909809$, $U_R=0.01743152$, worst axle 0.26909809; rear comparison `True`.

## Trajectory and energy scope

- Compared 55 controller/trajectory records across three FIR support witnesses, the unscaled first four seconds of the published digitized steering trace, and an admissible triangular high-rate sequence.
- The published trace peak is 4.128698 deg with maximum sampled rate 9.083915 deg/s; it is outside the declared 2 deg / 5 deg/s family and was not clipped.
- MPC: $N_p=8$, $N_c=4$, SLSQP, preview assumes the prescribed steering is known over the horizon; Table 3 non-LTR output constraints are evaluated on 5 ms predicted substeps. Total fallback count: 24/1000 MPC steps, including 0 on the four in-family trajectories; exact all-step median solve time: 3.188817 ms versus 0.002 ms for the archived FIR-augmented LQR arithmetic benchmark.
- Hydraulic energy is actuator load energy from $|P_iQ_{L,i}|$ only; it excludes pump efficiency, supply-side losses and thermal losses. Results are finite simulated-trajectory peaks, not support-LP guarantees.
- `Archived 48-point discrete LQR` remains the previously reported 0.158 bound; its gain is not retained for trajectory replay. `5 ms delay-aware feedback-only` remains the separate archived alpha=0.180, 170-plant 0.047 comparator, not a 20 ms candidate.

Exact per-candidate and per-trajectory JSON/CSV/TeX outputs are stored beside this summary. The archived `AARB_ARTICLE_1_Submit_Files/` tree is read-only.
- Front-LTR witness reference: sampled-LQR actuator load energy 208.726 J and peak total hydraulic load power 332.389 W.
- Front-LTR witness, Equal-current rear-protected FIR: load energy 229.355 J; peak total load power 273.977 W.
- Front-LTR witness, 20 mA balanced FIR: load energy 614.375 J; peak total load power 1830.891 W.
- Front-LTR witness, 20 mA rear-protected FIR: load energy 526.306 J; peak total load power 1812.572 W.
- Front-LTR witness, Constrained linear MPC: load energy 332.428 J; peak total load power 299.302 W.
- Three-support-witness aggregate, Sampled LQR baseline: mean load energy 227.578 J; largest peak total load power 332.389 W.
- Three-support-witness aggregate, Equal-current rear-protected FIR: mean load energy 241.527 J; largest peak total load power 313.372 W.
- Three-support-witness aggregate, 20 mA balanced FIR: mean load energy 504.844 J; largest peak total load power 1830.891 W.
- Three-support-witness aggregate, 20 mA rear-protected FIR: mean load energy 486.200 J; largest peak total load power 1812.572 W.
- Three-support-witness aggregate, Constrained linear MPC: mean load energy 364.723 J; largest peak total load power 330.944 W.