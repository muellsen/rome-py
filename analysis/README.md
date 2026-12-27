# Analysis and reproducibility

Experiment drivers call package code; numerical updates belong in `src/`.
The canonical manuscript is `paper/manuscript.qmd`. Numerical outputs under
`analysis/outputs/` are ignored by Git and accompanied by provenance sidecars.
`pipeline.py` records source/input/output hashes, settings, and the environment;
rendering verifies the recorded numerical dependencies before building the paper.

## Current manuscript workflow

Install the package with `python -m pip install -e ".[test,benchmark]"`.
The original R/C ROME comparator additionally requires R, Rcpp, and mvtnorm.
Quarto and TeX are required for the manuscript PDF.

```bash
make sources check rome-reference
python analysis/fetch_sources.py --scope data
Rscript analysis/export_glass.R
make algorithm-template
make figure1-complete
make revision-r4
make adahuber-reference adahuber-comparison
make optimized-cv
make optimized-figures
make riboflavin
make adaptive-huber-example
make figures pdf manuscript
```

- **ROME comparison:** `figure1_complete.py` runs the four original designs,
  nine original size combinations, ten replications per setting, and 100
  penalties per path. The three implementations are original R/C ROME,
  fixed-scale Python CD, and concomitant Python CD. `figure1_accuracy.py`
  checks returned solutions separately. Approximate returns remain labeled;
  native ROME's stopping criterion is not claimed to match the Python checks.
- **Unconstrained R4:** `revision_r4.py` compares concomitant CD with c-lasso
  Path-Alg and Douglas–Rachford at matched objective normalization and common
  accuracy requirements. Prepared solve, setup, and total times are separate.
  Read [the R4 audit](classo-r4-audit.md) before interpreting the comparison.
- **Glass prediction:** `optimized_real_parallel.py` retains the historical ten outer holdouts and
  five-fold inner CV on glass and B. subtilis, using separate model-specific
  null anchors. Filtering and transformations use only the relevant training
  fold. The current manuscript uses its glass results. The current riboflavin
  analysis is produced separately by `make riboflavin`, as described below.
- **Assembly:** `optimized_assemble.py` assembles numerical tables.
  `paper_figures.py` regenerates all eight current manuscript figures from
  verified saved results. `render_optimized.py` checks both numerical and
  figure provenance and records the rendered output. See [the full protocol](revision-protocol.md).

The optional AMP comparison requires separately supplied unpublished source
materials; they are not redistributed. The current application runs training-only five-fold cross-validation on
decorrelated B. subtilis data, then fits AMP and Concomitant CD at the same
selected objective. Earlier preset-penalty AMP outputs remain archived.

```bash
make optional-amp-check
make amp
make revision-amp
make optimized-figures
make riboflavin
make adaptive-huber-example
make figures pdf manuscript
```

## Coefficient-first Figure 1 revision

The restart correction is evaluated in a separate, resumable full-grid run:

```bash
python analysis/figure1_restart_revision.py
python analysis/figure1_restart_display.py
```

The first command reruns all 360 datasets with fresh fixed-scale Python,
concomitant Python, and native R/C timings. It saves results under
`outputs/figure1-restart-revision/` and rejects stale case checkpoints.
The second command checks the recorded dependencies, classifies numerical
accuracy, and writes the revised Huber and LAD timing figures to
`outputs/figure1-restart-display/`. It requires all 360 datasets.
These commands preserve the earlier Figure 1 results. Display adjustments
are recorded in `configs/figure1-restart-display.json`.

## Corrected R4 comparison

```bash
python analysis/r4_dr_budget_revision.py
python analysis/r4_restart_display.py
```

This revision uses the pinned PR60 source and the corrected coefficient-first
CD solver. It saves fresh paired scaling results with the native DR iteration
budget in `outputs/r4-dr-budget-revision/` and retains the certified trajectory
from `outputs/r4-restart-validated/`. Timed CD calls reject new Numba signatures
after an exact-signature warm-up. The display command reproduces CD fits
outside timing, records sweep counts, and writes figures and their provenance
to `outputs/r4-restart-display/`. Earlier R4 results remain separate.

## Corrected glass application

```bash
python analysis/glass_restart_revision.py
python analysis/glass_restart_display.py
```

This rerun retains all ten glass outer splits, training-only transformations,
model-specific null anchors, the 50-point grids, and five-fold CV. It uses the
corrected intercept path for concomitant fits and the unchanged compiled
fixed-scale kernel. Pointwise KKT residuals, dual gaps, and certified boundary
returns are saved in `outputs/glass-restart-revision/`. The protocol audit
compares the saved splits, transformations, anchors, and grids against the
archived experiment. Figures are written to `outputs/glass-restart-display/`.

## Additional diagnostics

- `make python-scale-timing`: paired fixed/concomitant timings with the same
  Python coefficient kernel on four declared validation datasets.
- `make scale-strategies`: three small fixtures comparing MM, scalar-root, and
  joint-prox scale updates at common accuracy.
- `make scale-path-benchmark`: 36 paired MM/root datasets and 30 penalties,
  preserving unsuccessful points and unattempted tails. The accompanying
  report is `scale-path-report.qmd`.
- `make implementation-audit`: pinned native ROME versus Python source and
  numerical checks, including stopping rules and isolated coordinate updates.
- `python analysis/export_submission.py`: source-only GitHub archive and audit.

Recorded timing kernels and historical manifests remain unchanged. Updating
README text does not require rerunning numerical experiments. Do not replace a
historical manifest to conceal changes to a numerical dependency.

## Historical pilots and audits

The commands below document earlier studies. They are retained for provenance;
they do not replace the current three-implementation Figure 1 computation.

## Implemented pilot

`small_scale_experiment.py` runs the dense prototype in fixed-scale and joint
MM1/MM8 modes, with matched coefficient optimality at the final estimated scale.
It saves raw timings, complete input arrays and solutions, summaries and a
Quarto table with a provenance sidecar. `make pilot` runs it. The initial weak-
penalty failure and first completed MM1 run are retained under outputs/.
See algorithm-design.md for the scale majorizer and stopping rules.

## R4 audit and timing

`r4_benchmark.py` compares prepared MM-CD, DR, and Path-Alg solves under a
common external accuracy gate. Read classo-r4-audit.md before interpreting
timings; stock and adjusted numerical settings are labeled separately.
`make r4` saves setup, prepared solver and total-call timings plus failures.
`make tables` assembles both equally important main comparisons. Old numerical
outputs are verified against their actual solver/driver dependencies while the
original complete source snapshot remains unchanged in their manifests; editing
manuscript prose alone does not require rerunning timed experiments.

Run `analysis/export_glass.R` with base R, then
`python analysis/convergence_amp_experiment.py` for sweep trajectories and the
AMP/real-data feasibility pilot. Inputs and the reference AMP snapshot are
hashed in `sources/data/registry.json`; all runs, including failed AMP attempts,
are retained in `analysis/outputs/convergence-amp-summary.json`. The opt-in
tracer instruments the production kernel and checks reproduction; it is never
used for timing. See `rome-differences.md` and `amp-overlap-audit.md` for scope.

Run make diagnostics amp for the reference AISTATS preprocessing diagnostic:
B. subtilis is reduced to 500 genes by the exact greedy correlation filter.
The primary pilot fits the filter on training X only. amp_source_protocol.py
separately matches the source's global predictor filter, split seed and 80%
training fraction, and audits support calibration across 120 settings. Both
AMP and CD receive identical filtered matrices and objective parameters.

Build the reference with python analysis/install_rome_reference.py and run
python analysis/rome_paper_experiment.py for protocol validation, or pass
--full for the full declared replication grid. ROME's native stopping rule and
joint KKT certification differ; inspect pointwise accuracy and unattempted tails
before interpreting times. No partial path is an eligible full-path speed result.
python analysis/r4_path_scaling.py varies n at p=2n and p at n=100, with fixed
accuracy and no DR tolerance/budget search.

Run make convergence after rome-validation and diagnostics to obtain sigma and
beta trajectories on the original compound-Gaussian and multivariate-t2 AR
cases, together with the glass and correlation-filtered B. subtilis cases.
All state-copy traces are excluded from timing studies.

Run python analysis/audit_incomplete_paths.py to diagnose the seven first failed
ROME-validation points. It preserves the historical outputs, uses verified warm
traces, compares scale batching with fixed-scale continuation, and constructs
independent feasible dual bounds and boundary lasso-LAD LP solutions.
Results and provenance are under outputs/incomplete-path-audit/.
The explanatory report is incomplete-path-audit.qmd. This is a diagnostic,
not a replacement timing benchmark or certification of unattempted path tails.

## adaHuber comparison

`make adahuber-reference adahuber-comparison` builds the checksum-pinned
adaHuber 1.1 release and compares its unchanged adaptive-lasso routine, an
explicitly objective-matched R adapter, and MM coordinate descent on one
selected ROME dataset at three penalties. The native routine is not labeled
a solver for the matched perspective objective. All returned solutions,
quality diagnostics, loaded-input timings and untimed trajectories are saved.
See [the audit and exact timing scope](adahuber-audit.md).

## Rebuilding the current figures

```bash
make figures                      # all main-text and supplementary figures
make pdf manuscript               # figures, verified PDF, verified HTML
```

The `figures` prerequisite runs once when both document targets are requested
in one make invocation. No estimation, random resampling, or timing is performed
by the figure generator. To reproduce the numerical results first, use the
experiment commands above. The optional AMP source remains a separately supplied
input to that experiment.

The shared design settings are in `analysis/configs/figures.json`. Every figure
is exported as vector PDF and 300-dpi PNG to `analysis/outputs/paper-figures/`.
The sidecar `provenance.json` records the generator and configuration hashes,
all plotted numerical inputs, their upstream manifests, and output hashes.
Missing or changed numerical dependencies stop generation. Missing or changed
figure dependencies stop the document build. Archived experiment figures are
preserved with their original numerical manifests.

| Output | Numerical driver | Saved input |
|:--|:--|:--|
| `rome-timing` | `figure1_complete.py`, `figure1_accuracy.py` | Full 360-dataset timing and accuracy summaries |
| `r4-scaling` | `revision_r4.py` | Scaling records with common-accuracy indicators |
| `r4-trajectory` | `revision_r4.py` | Saved coefficient and scale trajectories |
| `real-data` | `optimized_real_parallel.py` | First glass outer split, inner-fold losses and test predictions |
| `adaptive-agreement` | `adahuber_benchmark.py` | Coefficients, scales, reference fits and repeated CPU times |
| `adaptive-trajectory` | `adahuber_benchmark.py` | Saved reference-CD and matched-adaptation trajectories |
| `riboflavin` | `riboflavin_application.py` | Training-only CV, selected genes, and common CD/AMP predictions |

The generator uses the same accurate repetitions for all three scaling curves.
Timing bars show their full range, rather than uncertainty across independent
simulations. Figure 1 retains means and standard deviations over the ten
independent datasets per setting. The prediction bands describe variation
across the saved five validation folds. Neither convergence figure interprets
iteration counts as equivalent computational work across methods.

## Current riboflavin application

`make riboflavin` runs `riboflavin_application.py` using the explicit defaults
in `analysis/configs/riboflavin.json`. It makes a 57/14 training/test split,
fitting the 500-gene correlation filter and all transformations only on the
relevant training observations, including separately within each inner fold.
There is no additionally optimized intercept after mean centering.

The fixed-scale model selects minimum pooled five-fold validation MSE. The
common Concomitant CD/AMP comparison selects the lowest-error CV fraction for
which AMP attains the same positive-scale, nonzero-support final training
solution. Failed candidates and full fold diagnostics are saved. Held-out
responses do not enter selection. The support fraction calibrates AMP and is
excluded from the reported prepared-fit CPU time. This selects one estimator
computed by two algorithms, rather than two independently tuned models.

Outputs under `analysis/outputs/riboflavin-application/` include the summary,
all CV losses, fold and outer indices, retained genes, transformations, final
coefficients and predictions, repeated timing/accuracy records, AMP history,
and provenance. The source registry checks the supplied AMP solver checksum.
`paper_figures.py` regenerates the riboflavin figure and both tables from these
outputs. The old repeated riboflavin prediction and preset-penalty AMP outputs
are retained as historical experiments and are no longer used in the paper.

All displayed method names come from `method_labels` in
`analysis/configs/figures.json`. The canonical name is **Concomitant CD**.
Fixed-scale comparators are **Fixed-scale CD (Python)** and
**Fixed-scale CD (R/C)**. Table formatting uses method rows and numerical
columns with explicit units. Success-count columns are omitted from the
manuscript, while all accuracy and convergence records remain in the outputs.

## Adaptive-Huber example

`make adaptive-huber-example` runs the small Section 6.1 design from Sun,
Zhou and Fan (2020), using `analysis/configs/adaptive-huber-example.json`.
The ten-replication pilot compares the paper's three-fold-CV threshold rule,
Concomitant CD without a coefficient penalty, and OLS on Gaussian, t(1.5),
and log-normal errors. Both Huber estimates use the same Python kernel.
This isolates threshold/scale rules and is not a reproduction of the paper's
LAMM timing or its 100-replication Table 1. Tuning time is recorded separately.
The supplied PDF is registered by checksum in `sources/adaptive-huber.json`.
Numerical results and a provenance sidecar are written under
`analysis/outputs/adaptive-huber-example/`. `make figures` generates the
Section 4.3 comparison table from those results.

`make adaptive-huber-highdim` runs the selected Section 6.2 sparse design
from Sun, Zhou and Fan (2020). Both methods select penalties by three-fold
CV, with additional threshold selection for Adaptive Huber (CV). Ten
replications, all candidate diagnostics, data, fold assignments and final
coefficients are saved in `outputs/adaptive-huber-highdim/` with provenance.
`make figures` generates the Section 4.3.2 table and findings from these results.

The high-dimensional CV path includes certified zero-scale solutions via
the package boundary LAD-lasso LP. When a certified solution interpolates
the training response, the same minimum-l1 interpolator is continued to
smaller penalties with its dual certificate scaled by the penalty ratio.
Boundary LP costs are included in tuning time.

Figure 1 reports Huber CPU time: total prepared-path CPU minus the separately
recorded LAD-lasso boundary CPU, subtracted for each dataset before computing
means and standard deviations. Internal Huber checks and remaining path
bookkeeping remain included. The supplementary `rome-lad-timing` figure shows
boundary CPU separately on a linear axis, retaining zero times. Per-case
and aggregate times are exported as `paper-figures/rome-timing-components.json`
and `paper-figures/rome-timing-components.tsv`, with hashes in the figure
provenance sidecar. No fits, path points or datasets are dropped or rerun.

All manuscript figures share the method palette, markers and line styles in
`analysis/configs/figures.json`. Method colors use black, blue, vermillion,
green and reddish purple. Line styles and marker shapes also identify the
methods. Figure 3 coefficient traces use the separate `coefficient_colors`,
`coefficient_line_styles` and `coefficient_markers` settings, consistently
across the two upper panels. They do not reuse the method-color mapping.

`experimental-procedures.md` audits the data, dimensions, preprocessing,
tuning, refitting and evaluation protocols used in Sections 4 and 5,
including the common pooled CV criterion and the AMP eligibility restriction.

### Pinned c-lasso PR60 comparison

`make revision-r4-pr60` audits the prepared adapter against native calls,
then repeats the moderate R4 scaling and coefficient/scale trajectory
experiments. The source archive in `sources/classo-pr60.tar.gz` must match
`sources/classo-pr60.json`. The loader verifies its checksum and imports an
isolated extracted source tree, without changing installed packages.
The path adapter caches PR60's auxiliary R1 state with its default zero
Gram correction. DR retains native PR60 residual stopping. All returned
estimates undergo the common coefficient, scale and objective checks.
Setup, prepared solve and total times are recorded separately. Current
paper figures use `outputs/revision-r4-pr60/`. Historical
`outputs/revision-r4/` results remain archived and are not PR60 results.
The reported DR tolerance is `1e-9`, with its native stopping equation and
5000-iteration limit. The initial `1e-7` run is retained separately in
`outputs/revision-r4-pr60-tol1e-7/`, including every estimate outside the
common objective tolerance. The driver exposes `--dr-tol` and
`--output-name` for separately recorded sensitivity runs.

### Riboflavin prediction and revised AMP

`make riboflavin-prediction` verifies and reuses the saved training-only folds,
preprocessing and CV predictions, then refits fixed and concomitant models
at their separate minimum-CV penalties without an AMP restriction. It also
tests the checksum-pinned revised penalty-based AMP routine at that
concomitant penalty and at the historical common penalty. The latter is a
separate numerical comparison. AMP no longer receives a CD support target.
The source registry documents zero initialization and the absence of
executable damping. The full-state damping theorem establishes local
attraction, not convergence from zero. Current prediction figures use
`outputs/riboflavin-prediction/`; older matched-model prediction outputs
remain archived.

### Adaptive Huber calibration

`make adaptive-huber-calibrated` reproduces the Section 6.1 calibration
printed on page 260 of the supplied Sun--Zhou--Fan article, including the
3-by-3 constants and training-fold recalibration. Its increasing printed
penalty differs from the decreasing order in Theorem 3. The driver records
a reciprocal-scaling sensitivity separately rather than silently changing
the formula. It uses the same saved ten high-dimensional datasets, folds
and Concomitant CD fits. `analysis/audit_adaptive_calibration.py` verifies
all 30 existing low-dimensional thresholds and independently checks the
fixed-threshold convex fits. Source and archive checksums are recorded.
Current tables distinguish printed and reciprocal calibrations. Timings
measure our shared compiled coefficient implementation, not original LAMM.

### Current Adaptive Huber software-grid comparison

`make adaptive-huber-software` supersedes the printed/reciprocal calibration
experiment for the paper. It uses the author-linked I-LAMM default grid
constructions: 30 logarithmic penalties, five residual-MAD threshold factors,
and preliminary three-fold Lasso selection. The penalty family is explicitly
Lasso, whereas the native package defaults to SCAD. Our common outer CV folds,
training-only recalibration and compiled coefficient implementation are stated
in the manuscript. All preliminary calibration work is included in tuning
CPU time. Original native I-LAMM runtime is not claimed. The earlier printed
and reciprocal experiments remain archived, without an interpretation of the
paper/software difference. `audit_adaptive_software.py` checks exported R
defaults, grid endpoints, threshold factors and the preliminary convex objective.

### Completed extended riboflavin CV

`make riboflavin-extended` is the current prediction workflow. It preserves
the saved split, folds and training-only transformations, extends both grids
from 21 to 81 positions down to 0.001 of the null maximum, and uses the
optimized MM coefficient routine with safeguarded Newton polishing. Every
fold fit must pass the original-objective primal-dual gap check. Zero-scale
fits use the certified LAD solver. A separate cold-start audit checks both
selected penalties and their neighbors at tighter tolerances. Current figure
inputs are `outputs/riboflavin-prediction-extended/`. Earlier outputs remain
archived and are not overwritten. Figure generation refuses incomplete CV
curves. Fold checkpoints retain coefficients, scales, losses and diagnostics.

`make riboflavin-refined` additionally checks local penalty-grid resolution.
It adds 40 distinct positions around the initial minima, shared by both
methods. The 121-position grid is the current manuscript input, under
`outputs/riboflavin-prediction-refined/`. All folds and preprocessing remain
unchanged. A separate cold-start tolerance audit covers both refined minima
and their immediate neighbors.

### Original Adaptive Huber code

The high-dimensional comparison now uses the authors' native I-LAMM
implementation under an explicitly specified software protocol. This does
not reconstruct the original simulation scripts. The low-dimensional
comparison remains a declared Python implementation of the paper's
calibration. Primary-source checks are recorded in
`adaptive-huber-publication-audit.md`.

### Native authors' Adaptive Huber integration pilot

`make native-ilamm-pilot` installs unchanged I-LAMM from the checksum-pinned
source revision in `sources/ilamm-reference.json`, then runs native three-fold
CV on one saved high-dimensional dataset. The explicit configuration is
`configs/native-ilamm-pilot.json`. We select the Lasso option and use the
authors' software grid constructions, with native contiguous folds. This is
a declared available-code comparison, not a reconstruction of the published
simulation. The pilot checks the selected fixed-threshold fit against the
package's independent Python coefficient solver at the same penalty and
threshold. It does not compare the two different estimators' scale estimates.

Outputs in `outputs/native-ilamm-pilot/` retain native grids, CV scores, fold
assignments, coefficients, parameter values, independent optimality checks
and provenance. Native CV CPU includes preliminary calibration and its final
refit. A tighter-tolerance final fit is timed separately. R startup, source
compilation, file I/O and independent validation are outside these timers.
This one-dataset pilot does not supply replacement manuscript table entries.

### Ten-dataset native comparison

`make native-adaptive-comparison` runs the ten saved high-dimensional datasets
with native I-LAMM and Concomitant CD on identical native contiguous folds.
The configuration is `configs/native-adaptive-comparison.json`. Native grids
are constructed on the complete sample, as in the authors' routine.
Concomitant CD computes its null anchor on each training fold. Selection CPU
includes calibration, CV and an initial selected refit for both methods.
Five cold final fits are timed separately. The verified native pilot supplies
the unchanged native result for dataset zero. Per-dataset checkpoints,
solutions, diagnostics and provenance are under
`outputs/native-adaptive-comparison/`. Table 2 reads only the completed
combined result, with independent checks of all selected fits.

### Frozen paper display archive

The release `jcgs-draft-2026-12-21` supplies `paper-results.zip`. From the
matching checkout, `python analysis/paper_archive.py rebuild` verifies
its source and data checksums, regenerates all eight figures and checks
that every table matches. The archive is expected in `dist/`. The command
refuses to overwrite changed local result files. We validate this route in
a separate clean source copy, without private AMP inputs or downloaded
papers. Full experiment reruns remain separate from this display rebuild.
The manual GitHub Actions paper-figures job exercises the same command.

For optional AMP recomputation in a fresh checkout, copy
`sources/amp-revision.public.json` to `sources/amp-revision.json` and supply
the checksum-matched source at its declared `local_copy` path. The original
machine-local registry and unpublished source are not distributed. Archived
AMP numerical results can be displayed without those inputs.

The PR60 source fetch checks the original archive checksum. If GitHub's
upstream endpoint returns repackaged bytes, it uses the byte-identical
reference archive preserved in the draft release. Both downloads must pass
the same original checksum. We verified that the repackaged upstream archive
has the same complete file tree as the benchmark snapshot.

### Corrected riboflavin CV and AMP comparison

`python analysis/riboflavin_restart_revision.py` refits all 121 saved penalties
on each of the five training-only correlation-filtered folds. It preserves
the extended-grid and inserted-point accuracy thresholds, verifies the saved
fold transformations, and writes versioned checkpoints to
`outputs/riboflavin-restart-revision/`. Earlier results remain unchanged.

`python analysis/riboflavin_prediction_restart.py` selects each method by
pooled held-out CV error, refits the selected penalties, and checks the pinned
penalty-based AMP routine both at the concomitant CV penalty and at the earlier
common-solution penalty. Final-fit CPU timings exclude compilation and include
the original independent accuracy checks. Failed AMP runs are recorded and do
not alter model selection. Outputs are in `outputs/riboflavin-prediction-restart/`.
The unpublished AMP source must be supplied as described above.

`python analysis/riboflavin_restart_display.py` verifies these results and
regenerates the established figure and tables in
`outputs/riboflavin-restart-display/`.

### Corrected Adaptive Huber comparisons

`make adaptive-restart` recomputes Concomitant CD on the ten saved
high-dimensional datasets and the thirty low-dimensional datasets. The
high-dimensional driver `adaptive_restart_revision.py` verifies the archived
native I-LAMM CV selections and folds, refreshes the native fixed-parameter
refit timings, and recomputes all Concomitant CD CV paths and final fits.
Native selection CPU times remain archived measurements, explicitly recorded
in the configuration and generated timing note. The authors' calibration,
search grid and selected parameters are unchanged. Outputs are saved under
`outputs/adaptive-restart-revision/`.

The low-dimensional driver `adaptive_lowdim_restart_revision.py` retains the
paper-based threshold calibration and original data-generation stream. Both
Huber estimators use the shared optimized coefficient loop. Concomitant CD
uses coefficient-first MM scale updates. OLS and all saved input arrays are
checked against the archived experiment. Outputs are saved under
`outputs/adaptive-lowdim-restart/`.

`make adaptive-restart-tables` verifies the numerical dependencies and writes
the established tables, together with the timing note, to
`outputs/adaptive-restart-display/`. These review outputs do not overwrite the
archived experiments or automatically replace manuscript tables.

### Integrated manuscript results

`analysis/manuscript_results.py` maps the canonical figure generator to the
reviewed coefficient-first simulation, R4, glass, riboflavin and Adaptive
Huber results. `make figures` verifies those numerical inputs and rebuilds
the manuscript displays. Historical supplementary comparisons retain their
original kernels, checked against `sources/legacy-kernels/`, and are identified
as such in Supplement S1. Native Adaptive Huber selection costs are archived
measurements, while its final-fit costs are refreshed.

`make paper-archive` creates the portable display archive from these verified
inputs. `make paper-from-archive` regenerates displays without fitting models
or requiring the unpublished AMP implementation. The archive is a separate
release asset, while the repository retains the scripts and checksums.

### R4 revision with the native DR iteration budget

`python analysis/r4_dr_budget_revision.py` repeats the paired R4 scaling
benchmark for all three methods, using a DR limit of 500000 iterations and
the unchanged native residual tolerance of 1e-9. Outputs are versioned in
`analysis/outputs/r4-dr-budget-revision`. The previously certified trajectory
is retained with its original provenance. The earlier 5000-iteration results
remain in `r4-restart-validated`. We do not combine fresh DR timings with
historical timings for the other methods.

After the benchmark, `python analysis/r4_restart_display.py` and
`python analysis/paper_figures.py` regenerate the displays.
