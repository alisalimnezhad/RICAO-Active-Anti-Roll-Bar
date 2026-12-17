# RICO-D-26-01019 revision package

**Final status (December 9, 2026):** Six submission PDFs are compiled and checked. The response and cover letter are finalized, `outputs/environment_manifest.json` and `.txt` record the active environment, and all 63 baseline hashes pass. No heavy studies or simulations were rerun during the final audit; only the targeted R4.10 steering check was executed.

## Final pre-submission verification

- All six PDFs compile without fatal LaTeX errors or unresolved references/citations; extracted PDF text contains no `??` markers.
- Highlighted manuscript and supplement use clean structural blue marking for additions/reorganized material; the final PDFs were checked for the previously reported spliced tables, captions, and sentences.
- The R4.10 81-phase check distinguishes fixed physical FIR gain from fixed normalized taps. At the 75-km/h, 5%-payload plant, the fixed-physical-gain 1-degree case has $U_R=0.013439551$ and a $-47.8648\%$ one-sided margin; fixed normalized taps have $U_R=0.021472898$ and a $-136.2493\%$ margin. The 2-degree value is $U_R=0.016373994$. Correct rate-reversal counts are 7, 23, and 7, respectively.
- The hydraulic trade-off table reports the fixed 5% reserve rear margin as `4.755543%`. Table 15 retains the archived three-decimal worst-front precision; its source CSV does not contain unrounded values.
- The speed-scheduling 1/42 rear-comparison result uses the interpolated speed-matched LQR baseline $K(v)$ and a nine-phase LTR-only screen. Tables 15–16 evaluate all 170 and 42 plants against the frozen 70-km/h baseline at 81/41 phases, with all plants passing the one-sided rear test; the results are not contradictory.
### Final PDF inventory

| PDF | Pages | Bytes | Status |
|---|---:|---:|---|
| `Worst-Case Transient Bounds for Constrained Electrohydraulic Anti-Roll Control of Heavy Vehicles via FIR-Augmented LQR and Exact Mixed-Hold Lifting_Revised_Clean.pdf` | 29 | 7,997,787 | Compiled and checked |
| `Worst-Case Transient Bounds for Constrained Electrohydraulic Anti-Roll Control of Heavy Vehicles via FIR-Augmented LQR and Exact Mixed-Hold Lifting_Revised_Highlighted.pdf` | 29 | 7,998,766 | Compiled and checked |
| `Supplementary_Material_Revised_Clean.pdf` | 47 | 1,464,132 | Compiled and checked |
| `Supplementary_Material_Revised_Highlighted.pdf` | 47 | 1,462,419 | Compiled and checked |
| `Response_to_Reviewers.pdf` | 12 | 307,270 | Compiled and checked |
| `Cover_Letter_Revision.pdf` | 1 | 133,019 | Compiled and checked |

All six PDFs are present and verified for the revised submission package. The cover letter lists the six PDF files and identifies the archived reproducibility artifacts separately.

## Package layout

**Standalone execution prerequisites.** Run scripts from the workspace root. Some reproduction scripts import model/helper modules from the original `AARB_ARTICLE_1_Submit_Files/` tree or the separately cloned `Github_RICAO/` / `certified_aarb_v4/` modules at paths recorded in each script; make those sources available before rerunning. Study entry points can perform full numerical work, so use archived outputs for document-only changes and do not invoke a study merely to rebuild a PDF.

- `Worst-Case ..._Revised_Clean.tex` and `.pdf`: clean main manuscript.
- `Worst-Case ..._Revised_Highlighted.tex` and `.pdf`: highlighted revision with structurally clean blue markup; the PDF was checked against the final clean manuscript and untouched baseline.
- `Supplementary_Material_Revised_Clean.tex` and `.pdf`; `Supplementary_Material_Revised_Highlighted.tex` and `.pdf`: clean supplement and structurally highlighted revision.
- `Response_to_Reviewers.tex` and `.pdf`: current point-by-point response; `archive_internal_drafts/Response_to_Reviewers_RICO-D-26-01019.tex` is an obsolete internal draft.
- `Cover_Letter_Revision.tex` and `.pdf`: final cover letter with the complete six-PDF package list. `archive_internal_drafts/Revision_Cover_Letter_Revised.tex` is an obsolete internal draft.
- `outputs/environment_manifest.json` and `.txt`: active software, OS, and CPU environment details.
- `Title_Page_Revised.tex`, `Highlights.txt`, `Novelty_Statement.txt`, and `Graphical_Abstract.png`.
- `scripts/`: witness repair, intersample-remainder, descriptor/round-off, Sobol-projection, figure-generation, and graphical-abstract commands.
- `outputs/`, `tables/`, `figures/`: executed audit outputs, derived tables, and generated/updated figures. `tables/csv/` carries clean CSV copies.
- `baseline_sha256.txt`: hashes of the original submission files captured for preservation checks.

The legacy `Github_RICAO/` repository is not copied into this package; audit scripts import the existing workspace code/data by relative paths.

## Reproduction commands

Run from the workspace root with the preinstalled Python environment (no new environment or package installation):

```sh
python 'Revision Comments/After Revision/scripts/audit_witness_repair.py'
python 'Revision Comments/After Revision/scripts/audit_intersample_remainder.py'
python 'Revision Comments/After Revision/scripts/audit_descriptor_roundoff.py'
python 'Revision Comments/After Revision/scripts/audit_sobol_projection.py'
MPLCONFIGDIR='Revision Comments/After Revision/outputs/.mplconfig' python 'Revision Comments/After Revision/scripts/make_revision_figures.py'
MPLCONFIGDIR=/tmp/mpl_1a python 'Revision Comments/After Revision/scripts/regenerate_step1a_figures.py'
python 'Revision Comments/After Revision/scripts/make_graphical_abstract.py'
```

The Sobol projection script uses separate scrambled 50-dimensional nets with seeds `2026092705` (512 points) and `2026092710` (1024 points). Its 50 coordinates are disjointly allocated to operating, plant, feedback, and FIR blocks. Projection diagnostics are not a plant-response effective-dimension estimate, and the script does not perform the symmetric stress audit.

The Step 1-A plot command is data-only: it reads the staged table CSVs and archived envelope JSON, uses no simulation or candidate search, and writes six 600-DPI PNGs plus vector PDFs under `figures/`. It replaces unavailable plant-wise reserve distributions and gain-sweep curves with only the summary points preserved in the revision package.

Step 1-C constrained-baseline, trajectory and hydraulic audit (run from the workspace root):

```sh
MPLCONFIGDIR=/tmp/mpl_1c OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python 'Revision Comments/After Revision/reproduction/package1_studies/constrained_baselines_and_energy.py'
```

This screens 1,024 five-axis discrete-LQR designs, verifies its ranked support-LP shortlist, then compares retained controllers on five common steering sequences using constrained MPC and clipped-LQR trajectory simulations. Hydraulic load power/energy uses 5-ms exact plant propagation and `numpy.trapezoid`; it excludes pump efficiency and thermal/supply losses. If complete `systematic_discrete_lqr_search.json` and 55-record `constrained_controller_trajectory_metrics.json` outputs already exist, add `--reuse-trajectories` to regenerate derived tables and summaries without rerunning DARE screening or MPC trajectories.

Compile LaTeX deliverables from `Revision Comments/After Revision/` using the following cycle for the manuscript:

```sh
pdflatex -interaction=nonstopmode -halt-on-error 'Worst-Case Transient Bounds for Constrained Electrohydraulic Anti-Roll Control of Heavy Vehicles via FIR-Augmented LQR and Exact Mixed-Hold Lifting_Revised_Clean.tex'
bibtex 'Worst-Case Transient Bounds for Constrained Electrohydraulic Anti-Roll Control of Heavy Vehicles via FIR-Augmented LQR and Exact Mixed-Hold Lifting_Revised_Clean'
pdflatex -interaction=nonstopmode -halt-on-error 'Worst-Case Transient Bounds for Constrained Electrohydraulic Anti-Roll Control of Heavy Vehicles via FIR-Augmented LQR and Exact Mixed-Hold Lifting_Revised_Clean.tex'
pdflatex -interaction=nonstopmode -halt-on-error 'Worst-Case Transient Bounds for Constrained Electrohydraulic Anti-Roll Control of Heavy Vehicles via FIR-Augmented LQR and Exact Mixed-Hold Lifting_Revised_Clean.tex'
```

For standalone documents, run `pdflatex -interaction=nonstopmode -halt-on-error <file.tex>` twice. The final highlighted sources use structural blue marking around new or reorganized material to avoid splicing artifacts; do not regenerate them by blindly accepting raw `latexdiff` output around moved tables and sections. The highlighted supplement includes a highlighted-only alias for a deleted baseline label referenced in deleted text.

## Audit scope and known limitations

- `witness_repair_audit.json` checks the limiting baseline witness against the declared amplitude/rate polytope and quantifies the objective change.
- `intersample_remainder_audit.json` checks the archived linear-model remainder reconstruction and endpoint inclusion for its phase grid. It is not itself a bound for nonzero initial conditions or an expanded horizon; Step 2-B adds separate finite screens for the stated starts and horizons.
- `descriptor_roundoff_audit.json` has status `PARTIAL`. Its interval arithmetic covers selected operations on rounded archived matrices, not the full physical-model assembly or every lifted-map construction error; it is not an end-to-end formal proof.
- `sobol_projection_audit.json` diagnoses the 50-coordinate nets; the completed Step 1-B audit separately evaluates plant-only and paired plant/controller perturbations with disjoint scrambled Sobol coordinates. It reports gate overlaps, stable-record severity, and coordinate-wise sensitivity associations. These finite deterministic samples are diagnostics, not reliability estimates, causal effects, or continuous-parameter enclosures.
- Step 1-C includes systematic discrete-LQR screening, constrained-MPC/clipped-LQR trajectory comparisons, and simulated hydraulic actuator-load power/energy. These do not establish nonlinear or hardware guarantees, and load energy excludes pump efficiency and thermal/supply losses.
- Step 2-A and Step 2-B add finite actuator-arm/payload, rear-model/sign, steering-family, nonzero-initial-state, long-horizon, repeated-maneuver and alternative-tap diagnostics. Step 3-A adds finite delay/jitter, hydraulic-corner and speed-scheduling screens; Step 3-B adds observer/noise trajectory evaluation and expanded nonlinear-surrogate screening. Experimental/HiL/commercial-multibody validation and formal continuum LPV/parameter proofs remain open. None of these numerical screens is a general guarantee.

## Step 1-C status (2026-12-08)

- The five-axis DARE grid has 1,024 candidates; all are Schur-stable. Five-phase screening led to 35 41-phase checks and eight 81-phase checks. Candidate 177 is the best balanced verified shortlist member ($U_F=0.121319$, $U_R=0.073146$); candidate 1012 is the rear-protected member ($0.269098$, $0.017432$) with a positive 0.003074 one-sided rear margin.
- Constrained MPC uses $N_p=8$, $N_c=4$, SLSQP and 5-ms predicted constraints. It records 24 fallbacks in 1,000 steps, all on the unscaled out-of-family reference and none on the four in-family trajectories; median solve time is 3.188817 ms/update.
- `outputs/package1/constrained_controller_trajectory_cases.tex` provides the per-case comparison; `hydraulic_power_energy.tex` contains per-case load power, energy, RMS current and spool travel. Front-witness summary tables and JSON/CSV records accompany them.
- This dated entry records the intermediate Step 1-C build only; its page counts and open-work status are superseded by the final package inventory at the top of this README.

## Step 2-A status (2026-12-08)

- `reproduction/package2_studies/plant_payload_sensitivity.py` runs the focused Step 2-A checks sequentially and imports the archived linear model read-only. Outputs are in `outputs/package2/`; The grayscale summary figure is `figures/package2_plant_payload_sensitivity.png` (600 DPI; fonts at or above caption scale) with a vector `.pdf` companion.
- At the nominal 0.50-m actuator arm, the fixed 5% FIR gives `rho=0.875755`, `U_F=0.054867`, `U_R=0.020028`, 19.3812-mA peak current and 0.9691 maximum non-LTR utilization. The fixed policy is stable on all 45 arm/skeleton cases; 12/45 matched-plant LQR redesigns are unstable.
- At the original 75-km/h rear-margin limiting plant (`mu=0.05`, `h_p=1.475 m`), the 81-phase margins are 0.335966% for the original controller and 5.500302% for the reserve redesign. The redesigned controller's archived 170-plant minimum is 5.147911% at the distinct 10%-payload, 1.80-m case. Rear-parameter perturbations at `+/-10%` produce redesign margins from -54.5128% to +15.6204%; these are diagnostics, not uncertainty enclosures.
- The common-axis unsprung free-body check gives `+5.1993 N m` at 1-mrad rear roll. Symmetrizing the rear term changes nominal selected-FIR `rho` from 0.87575522 to 0.87575493 and `(U_F,U_R)` from `(0.054645,0.019530)` to `(0.054646,0.019565)` at 41 phases; no headline conclusion changes. Source-axis ambiguity remains qualified rather than declared a definitive typo.
- The passive rear reference has 102 vertices over 10 s and a 0.08265-s median sample spacing. Bounded time/ordinate perturbations give a 9.6276--10.9000% RMS-mismatch sensitivity range (not a confidence interval), against the archived 8.989% discrepancy.
- Full derivations, per-offset/support tables, static-bias results and rear sign/digitization tables are included in the clean supplement. Step 2-B status and the remaining Package 3 work are recorded below.
- Final clean builds after Step 2-A: manuscript PDF is 24 pages (6,462,508 bytes) and the Supplementary Material PDF is 28 pages (790,224 bytes). Final passes have no fatal errors or unresolved citations/references; nonfatal longtable glue diagnostics remain in Package 1 tables and the new stability table. All 63 baseline SHA-256 checks pass.


## Step 2-B status (2026-12-09)

- `reproduction/package2_studies/steering_init_horizon_fir.py` imports the Step 2-A model helpers read-only and runs the focused steering, affine-initial-state, horizon and FIR-tap studies sequentially. Data products are in `outputs/package2/`; the 600-DPI grayscale/vector summary is `figures/package2b_init_horizon_fir.png` and `.pdf`.
- Across 50--75 km/h, sampled-LQR transient lateral-acceleration bounds range 1.9989--4.1513 m/s² (0.2038--0.4232 g), and the fixed FIR bounds range 2.1714--4.3343 m/s² (0.2213--0.4418 g). The assumed 18:1--22:1 steering ratio maps the declared road-wheel family to 36--44° wheel angle and 90--110°/s wheel rate.
- On the limiting 75-km/h plant, the 1°/5°/s family has `eta=0.10`; its exact FIR witness gives rear bound 0.0214729 versus a 0.00908908 baseline lower witness (-136.25% margin). The same-witness rear output changes from -0.00314276 (LQR) to +0.0214281 (FIR), with 581.82% absolute-excursion increase; the 2° case has `eta=0.05` and +5.50% margin.
- At 70 km/h, 0.5° and 1° cornering starts raise the five-phase/remainder front/rear estimates to (0.098465, 0.099040) and (0.156119, 0.162159), with 24.240 and 45.893 mA peak current. The tested roll/pressure box gives (0.106420, 0.161233) and 209.793 mA. These affine screens are outside current authority, not constrained-performance claims.
- At 50 km/h, the near-marginal `0.8 A_p` case has `rho=0.999238`, `tau_1/e=26.24 s`; its front/rear bounds grow from (0.086202, 0.099659) at 4 s to (0.173499, 0.216878) at 20 s, and current grows from 213.59 to 787.05 mA. Nominal-area bounds remain about (0.03803, 0.03563). The 12-s three-cycle replay remains trajectory evidence only.
- Four re-synthesized six-location/two-channel FIR banks (12 coefficients each) retain 4.163--4.198% rear margin and about 0.985 maximum utilization. The older FIR-order sweep remains direct truncation without retuning. `Step2B_Summary.md`, CSV/JSON/TeX tables, the complete 200-knot witnesses and the refined affine-term/current-in-mA table are archived in `outputs/package2/`.
- Step 2-B checkpoint builds (before the Package 3 updates) were 25 manuscript pages and 32 supplement pages. Subsequent clean-build results are recorded under Steps 3-A and 3-B below.


## Step 3-A status (2026-12-09)

- `reproduction/package3_studies/delay_hydraulic_scheduling.py` runs the sequential delay/jitter, joint-hydraulic and speed-scheduling studies. Results and row-wise records are in `outputs/package3/`; the summary is `outputs/package3/Step3A_Summary.md` and the grayscale 600-DPI/vector figure is `figures/package3_delay_hydraulic_scheduling.png` / `.pdf`.
- The fixed 5-ms delay-aware design has 9/9 stable skeleton plants at 5 ms (`rho_max=0.963225`, `U_F=0.046397`, `U_R=0.046693`, 9.072 mA); at 7.5 ms utilization reaches 1.148, and at 10 ms only 3/9 remain stable. It assumes fixed nominal latency, not an online delay measurement. All eight seeded jitter replays remain numerically finite and 4/8 pass the output gates; unscaled reference-trace replays are outside the steering family.
- The six-parameter joint ±5% hydraulic box has 64 vertices. The conservative `alpha=0.90` candidate uses a seven-corner FIR bank and 0.93 guards. Nominal `(U_F,U_R)` is `(0.050015,0.046205)` versus `(0.054645,0.019530)` for the fixed reserve policy; the candidate's one-sided rear margin is `-125.336%`, so it does not preserve rear non-degradation. Its selected-corner screen is stable 7/7 but rear-pass 0/7; both policies have 0/128 full passes on the hydraulic-only Sobol net. The largest screened gain scale stable over all ±10% vertices is `0.75`.
- Rear-protected gain/FIR nodes at 50/70/75 km/h use linear interpolation. On 42 structured plants the scheduled rear test passes 17/42 (40.48%); dense-grid maximum `rho=0.895142` and largest adjacent `U_F/U_R` changes are `0.000843244/0.000381359` per km/h. All 16 time-varying speed/error replays remain numerically finite and 11/16 pass the output gates, with maxima `R_F=0.051461`, `R_R=0.046408`, and 31.775 mA. Static grids and trajectory replays are not continuum or time-varying-plant guarantees.
- The clean manuscript and supplement were updated with the finite-scope results, coefficient tables, corner screens, and scheduling-error records. Step 3-B observer/noise and expanded nonlinear-surrogate screens were completed subsequently; experimental/HiL/commercial-multibody validation remains open.
- Reproduce from the workspace root with `MPLCONFIGDIR=/tmp/mpl_3a PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python 'Revision Comments/After Revision/reproduction/package3_studies/delay_hydraulic_scheduling.py'`. The script reuses completed checkpoints where present and exports CSV/JSON/TeX tables plus the summary figure.
- Final clean builds on December 9, 2026: manuscript PDF is 27 pages (7,660,119 bytes; modified 2026-12-09T11:27:03.314053Z) and Supplementary Material PDF is 42 pages (847,326 bytes; modified 2026-12-09T11:27:26.290447Z). Final passes have no fatal errors or unresolved citations/references. The supplement emitted inherited nonfatal longtable glue diagnostics in earlier Package 1/2 tables.
- All 63 baseline hashes pass. Temporary LaTeX auxiliaries and `__pycache__` directories were removed after the builds. Build transcripts and the SHA-256 report are retained in `outputs/package3/`.

## Step 3-B status (2026-12-09)

- `reproduction/package3_studies/observer_and_nonlinear_validation.py` generates the observer/noise and nonlinear-surrogate diagnostics without rerunning Package 1, Package 2 or Step 3-A. JSON/CSV/TeX records and `Step3B_Summary.md` are under `outputs/package3/`; the grayscale 600-DPI PNG and vector PDF are `figures/package3_observer_nonlinear_summary.png` and `.pdf`.
- The six-output sensor matrix has observability rank 10/10; the exact plant/observer closed-loop radius is 0.965508 for both sampled LQR and fixed 5% rear-reserve FIR. Across 40 replays, 24/30 legal-witness records pass trajectory gates. All six nonzero initial-estimation-error legal records exceed the 20-mA command limit (maximum 53.236 mA). Seeded-noise peaks are $R_F/R_R=0.157099/0.024063$, current is at most 18.717 mA, and maximum RMSE for $\beta,\phi_{uF},\phi_{uR}$ is 0.003928/0.005842/0.001690 degrees. At 75 km/h and 10% payload, nominal-observer mismatch gives legal-witness maxima 0.203568/0.091859.
- The 12-case screen contains 24 controller/case pairs with matched linear and Jacobian-matched nonlinear replays. Rear LTR increases in 11/24 controller-case pairs; the maximum increase is 27.94% on the high-payload J-turn for the 5-ms delay-aware redesign. These are finite trajectory diagnostics, not output-feedback bounds or physical nonlinear validation. The evaluated MPC uses prescribed-steering preview over a 160-ms horizon ($N_p=8$), making it information-advantaged over the causal FIR controller.
- Reproduce from the workspace root with `MPLCONFIGDIR=/tmp/mpl_3b PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python 'Revision Comments/After Revision/reproduction/package3_studies/observer_and_nonlinear_validation.py'`.
- The final six-PDF inventory and verification status are recorded at the top of this README; the earlier file-size snapshots in the stage logs are intermediate builds.

## Environment

The executed scripts use Python with NumPy, SciPy, pandas, Matplotlib, and mpmath. Exact runtime versions are available with:

```sh
python -c 'import numpy, scipy, pandas, matplotlib, mpmath; print(numpy.__version__, scipy.__version__, pandas.__version__, matplotlib.__version__, mpmath.__version__)'
```

LaTeX and BibTeX executables are `pdflatex` and `bibtex`. This run does not assert an ECU target, a physical test system, or a particular hardware platform.

## Baseline preservation

From workspace root, verify the original submission files against the captured manifest:

```sh
sha256sum -c 'Revision Comments/After Revision/baseline_sha256.txt'
```

## Step 1-B: Symmetric Sobol stress audit

The plant-only and symmetric plant/controller stress audit is implemented in `reproduction/package1_studies/symmetric_stress_audit.py`. It imports the archived v14 model/support code read-only from `Github_RICAO/`. Proposed-unstable records short-circuit before support LPs. Results, full record JSONL, projection diagnostics, mutually exclusive gate combinations, severity and sensitivities are written beneath `outputs/package1/`; Figure 10 and the clean manuscript/Supplementary Section 9 are regenerated from those outputs.

Run from the workspace root, sequentially, with the installed Python environment:

```sh
MPLCONFIGDIR=/tmp/mpl_1b_recover PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python 'Revision Comments/After Revision/reproduction/package1_studies/symmetric_stress_audit.py'
```

The script has no partial-bank option: it runs sequentially, checkpoints each completed record, and resumes missing records on the next invocation. Use `--force` only to discard and recompute every checkpoint. The source baseline under `AARB_ARTICLE_1_Submit_Files/` is read-only. Outputs include both complete plant-only and symmetric JSONL record banks, the archived asymmetric comparison, 1-D/2-D Sobol projection diagnostics, mutually exclusive gate combinations, severity statistics, full 50-coordinate rankings and top-eight LaTeX tables. Figure 10 is exported as 600-DPI PNG and vector PDF. On 2026-12-08, all 3,072 records completed with zero model/support errors; full-pass counts are 183/512 and 234/1024 (plant-only), and 118/512 and 139/1024 (symmetric). The clean manuscript and supplement are compiled after artifact generation; the exact command and final status are recorded below.

### Step 1-B executed verification (2026-12-08)

- Completed all 3,072 plant-only and symmetric records sequentially, with zero model-assembly or support-solver errors. Proposed-unstable records preserve both radii and skip support LPs/output evaluation; the four banks resume from their JSONL checkpoints.
- Full-pass counts are plant-only `183/512` at ±5% and `234/1024` at ±10%; symmetric paired-gain counts are `118/512` and `139/1024`. Archived asymmetric comparator counts remain `100/512` and `109/1024`.
- Generated `outputs/package1/audit_summary.json`, four complete per-bank JSONL files, projection metrics and all 1,225 pair diagnostics per net, mutually exclusive gate combinations, stable-record severity, full sensitivity rankings, 41/81-phase critical refinements, CSV/TeX tables, and `Step1B_Summary.md`.
- Figure 10 is `figures/combined_robustness_summary.png` (600 DPI) plus vector `figures/combined_robustness_summary.pdf`; it uses a labeled grayscale heatmap and hatched grayscale correlation bars.
- The clean manuscript compiles to 21 pages and `Supplementary_Material_Revised_Clean.pdf` to 12 pages. Final pass transcripts are retained as `outputs/package1/clean_manuscript_pdflatex_final.txt`, `outputs/package1/clean_manuscript_bibtex_final.txt`, and `outputs/package1/clean_supplement_pdflatex_final.txt`. Final LaTeX/BibTeX passes have no fatal errors or unresolved citations/references; only nonfatal PDF-bookmark metadata warnings remain in the manuscript pass.
- Reproduction commands: run the audit command above from the workspace root. From `Revision Comments/After Revision/`, run `pdflatex -interaction=nonstopmode -halt-on-error -file-line-error 'Worst-Case Transient Bounds for Constrained Electrohydraulic Anti-Roll Control of Heavy Vehicles via FIR-Augmented LQR and Exact Mixed-Hold Lifting_Revised_Clean.tex'`, then `bibtex 'Worst-Case Transient Bounds for Constrained Electrohydraulic Anti-Roll Control of Heavy Vehicles via FIR-Augmented LQR and Exact Mixed-Hold Lifting_Revised_Clean'`, then the same `pdflatex` command twice; compile `Supplementary_Material_Revised_Clean.tex` with `pdflatex` three times.
- `sha256sum -c 'Revision Comments/After Revision/baseline_sha256.txt'` passes all 63 original baseline files; `AARB_ARTICLE_1_Submit_Files/` remains unchanged.