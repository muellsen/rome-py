# Revision following the supplied peer-review report

The report is a set of recommendations, not verified findings. We checked its
claims against the manuscript, numerical drivers and implementation.

- **A. Scale and adaptive robustness.** The Discussion now distinguishes
  Gaussian-calibrated concomitant scale from an adaptive robustification
  threshold. Our Adaptive Huber multiplier is selected by CV, not by direct
  minimization of a theoretical risk bound. We do not assert a general
  contamination-versus-heavy-tail ordering. The low-dimensional comparison uses the paper-based response-standard-
  deviation rule. The high-dimensional comparison uses the specified
  software residual-MAD grid under infinite-variance t(1.5) noise. Bounded
  residual scores alone do not control predictor leverage.
- **B. Convergence.** The main text distinguishes descent, global optimality
  of stationary interior points, and convergence of the entire sequence.
  New S9 proves a conditional result for exact full cyclic MM/CD: compact
  intermediate iterates separated from zero scale and unique scalar
  coefficient minimizers imply globally minimizing accumulation points.
  A unique joint minimizer additionally implies convergence of the sequence.
  Tseng (2001) and Razaviyayn, Hong and Luo (2013) provide the relevant
  coordinate-minimization and upper-bound frameworks. We do not claim those
  hypotheses automatically hold for screened finite-tolerance implementations,
  optional Newton steps, nonunique high-dimensional fits, or boundary paths.
- **C. Working sets.** The main text and S2 now document the dynamic working
  set, its initial full sweep, reactivation by full optimality checks, the
  default five-sweep interval, early checks, and the mandatory full check
  before termination. There is no strong-rule or safe screening. We distinguish
  the cost of a working sweep from the O(np) full score checks. Algorithm 2
  displays the every-sweep full-check variant.
- **Minor points.** We clarify that rho is fixed and dimensionless, index the
  inner MM scales in both PDF and HTML algorithms, and explicitly state the
  dimension of beta0. The first sixteen entries agree with the simulation
  configuration, with p-16 trailing zeros for each reported p. Figure 1 has
  more panel spacing, horizontal predictor labels and a separate sample-size
  label row, controlled in analysis/configs/figures.json.

This revision changes exposition, pseudocode notation and figure layout.
It changes neither solver code nor numerical experiment settings. Existing
numerical outputs are verified before the figure and manuscript rebuilds.

## Later review: Algorithm S1 smoothness notation

We replaced the formal classical-Hessian notation in Algorithm S1 with the
explicit restricted gradient and active-segment curvature matrix in S2. The
gradient includes the L1 penalty on penalized nonzero coordinates and zero
penalty contribution for an unpenalized intercept. The curvature uses only
strictly interior Huber residuals, matching `optimized._polish`. At a Huber
breakpoint we assign zero curvature contribution for that observation.
The original-objective Armijo check also covers steps crossing Huber
breakpoints or coefficient signs. PDF and HTML descriptions use the same
definitions. This correction changes neither solver code nor numerical
results. Other items in the later review remain open unless separately
recorded as completed.

## Later review: boundary intercept and zero-penalty scope

We added the primal LAD-lasso LP with a free, unpenalized intercept in S3.
Its dual already has the zero-sum constraint. Centering the returned LP dual
removes numerical drift before scalar rescaling, rather than compensating
for a penalized or omitted primal intercept. Algorithm 4 explicitly displays
the no-intercept formulation, and its correlation constraint applies to
penalized predictor columns in the intercept extension.

Algorithms 2 and 4 retain their positive-penalty scope, matching the current
boundary implementation. We explicitly distinguish the unpenalized
low-dimensional experiment: it applies the coefficient/MM iterations at
lambda0=0 directly and never calls the boundary LP. We checked all 30
recorded concomitant fits and found strictly positive scales, with minimum
1.0696694065. Thus no 0/0 dual rescaling convention is needed for Algorithm 4.
Its positive-numerator/zero-norm convention remains stated.

We also replaced the undefined intercept score sum by its explicit Huber
score expression and renamed Algorithm 4's dual shrinkage factor gamma in
both PDF and HTML, reserving alpha for the elastic-net mixing parameter.
No solver code or numerical output changes in this increment.

## Later review: distributional summaries for Tables 1--3

We retain the main mean/SD summaries and add supplementary median and
first/third quartiles for low-dimensional coefficient errors,
high-dimensional coefficient and prediction errors and support sizes, and
glass prediction errors and support sizes. S12 uses the exact saved fits
from the three main tables. Quartiles use linear interpolation and all ten
results are retained. The main captions point to S12.

We explicitly identify the large-support high-dimensional replication:
Concomitant CD selects 111 variables once and at most 15 in the other nine
replications. Its median support is 4, compared with 15.5 for Adaptive
Huber. These estimates pass the original accuracy requirements. We add no
replications and change no solver settings or stored numerical fits. The
canonical display generator and portable archive rebuild include the new
tables and a machine-readable summary of medians, quartiles and ranges.

## Later review: low-dimensional Adaptive Huber interpretation

We replaced the generic solution-agreement paragraph after Table 1 with a
local discussion of threshold calibration. We checked Section 6.1 of the
supplied original Adaptive Huber article, the current driver configuration,
and all 30 paired saved fits. The stated paper-based low-dimensional rule
uses the response standard deviation and three-fold CV. All 30 selected
adaptive thresholds exceed the corresponding concomitant Huber thresholds.
We explain the infinite response variance for t(1.5), the sensitivity of
empirical response variance to large log-normal observations, and the
sensitivity of squared-error validation. These are calibration considerations,
not a demonstrated decomposition of the coefficient-error differences or a
general ranking of the methods. We retain the distinction between the
adaptive threshold and a concomitant noise-scale estimate. No experiments,
software or numerical tables change in this increment.

## Later review: high-dimensional selection and final-fit costs

We added a main-text paragraph distinguishing one selected fit from the
complete CV procedure. Concomitant CD evaluates 63 fold fits per dataset,
including weak penalties that require substantial iteration or LAD-lasso
boundary computations. Adaptive Huber additionally calibrates a preliminary
Lasso and searches 150 penalty--threshold pairs. Selection times therefore
compare the stated complete tuning procedures.

We checked all 630 saved CV diagnostic records. There are 296 zero-scale
solutions, including 22 continuations of a preceding interpolating fit.
Two positive-scale fits exceed the initial 5000-sweep budget, with maximum
27954 total sweeps. S11 reports these counts. The diagnostics do not provide
a per-component CPU decomposition, so we do not assign a measured fraction
of selection CPU to boundary solves or refinement. The archived native
selection-time qualification remains in the caption and S11. No numerical
fits, recorded timings or solver code change in this increment.

## Section 3.4: focused structural revision

At the author's request, we removed the computational-remark structure
from Section 3.4. The section now follows objective descent, conditional
positive-scale convergence, and the zero-scale joint certificate. A numbered
descent chain and a numbered relative primal-dual gap replace repetitive
explanation. The convergence hypotheses and the scale dual-ball constraint
remain explicit. The full argument remains in S9.

We moved computational cost and the remaining implementation details to
S2, retaining a brief main-text statement of the working-set check interval
and full checks before termination. The coefficient-first order is now
stated consistently: MM scale steps follow the coefficient sweep. The
old computational remark incorrectly described the reverse order.
This is a manuscript correction only. The existing corrected solver,
experiments and timing results are unchanged.

## Focused figure and algorithm layout pass

At the author's request, we reduced figure heights while retaining the
plot width, font sizes, palette, symbols and numerical content. One-row
figures use height 3.0 inches, two-row figures 5.2 inches, and Figure 1
6.2 inches. All sizes remain explicit in the figure configuration.
Figure captions are single-spaced in small type, and float separation is
reduced. Float barriers replace the four forced page breaks, retaining
figure ordering without requiring a new page when no float is pending.
Algorithms retain small type, with line stretch 0.97 and a common 1-point
vertical-rule skip. Their mathematical instructions and ordering are
unchanged. Numerical fitting and timing kernels are unchanged.


## Full review corrections and Discussion, 23 December 2026

We corrected the two glass CV exclusions, the maximum joint objective-gap
bound (0.139), the low-dimensional fitting-method attribution, the scalar-root
endpoint, and the scale-normalization correspondence. We separated predictor
rows, columns and fold matrices and removed the conflicting glass iteration
symbol. The boundary lower bound now has a conjugate-based derivation.

The R4 text and caption identify the excluded dataset's dimension and the
resulting single-dataset timing summary. The riboflavin metrics now have
explicit, different denominators, and the separate AMP penalty is linked to
its null-model fraction. We added the recorded Python environment and a
code-availability statement. Supplementary development-history prose was
replaced locally by the final protocols, retaining source and archived-timing
qualifications that affect interpretation. The optional four-dataset timing
table remains in the supplement.

The Discussion now proceeds from the method to computational results,
adaptive-Huber comparisons and prediction, then MM selection, boundary
computation, convergence questions and grouped scales. The proposed grouped
extension remains future work, without pilot performance claims.

The reporting audit in analysis/manuscript_reporting_audit.py reproduces the
new counts and variance ratio from saved fits and records their provenance.
It performs no fitting or timing. Numerical kernels, recorded fits and timing
measurements are unchanged. The exact benchmark CPU model is not established
by the recorded platform metadata. Reviewer access to the private AMP source
also remains to be arranged. We do not invent either detail.


## JCGS comparison, focused streamlining and Figure 1

We compared the presentation with the latent-correlation, constrained-lasso
and hqreg papers. The editorial comparison is recorded in
paper/jcgs-comparison-2026-12-23.md. We retained the main objectives,
model-generating formulas, penalty paths, accuracy qualifications and both
computational comparisons. Foldwise calibration, simulation exit breakdowns,
glass transformation details and tuning-work counts are now in S1, S3, S5
and S11. Section 5 and both applications begin with what we predict and
compare. The prediction and AMP solver comparisons remain distinct.

At the author's request, Figure 1 now draws separate line segments for each
sample size n. The shared supplementary LAD-timing figure uses the same
grouping. Means, standard deviations, points, colors and returned-fit
classifications are unchanged. The figure configuration records the grouping,
and the figure, archive and PDF provenance are regenerated after the change.


## Section 3.1: algorithm before explanation

Following the author's preferred order, Section 3.1 now gives a short
introduction and Algorithm 1 before explaining the coordinate update.
The explanation defines the partial residual and the precise scalar
problem returned by ExactHuberCoordinate, then describes its piecewise
quadratic structure and affine derivative root. The full coefficient
optimality condition and stopping rule follow. Directional search and
sorted-event notation now accompany Algorithm 3 in both PDF and HTML.
The pseudocode, mathematical claims and numerical results are unchanged.

### Penalty notation: lambda throughout

We use $\lambda$ for the fixed-scale coefficient penalty in Algorithms 1 and 3 and their explanation. Algorithm 2 passes $\sigma\lambda_\ell$ directly to the scalar subroutine. We retain $\lambda_0$ for the joint objective and remove the auxiliary $\eta$ notation from the supplement, including the elastic-net conversion. This revision changes notation only.

### Section 3.3: concise algorithm exposition

We introduce Algorithm 2 through its coefficient sweep and MM scale step, followed by the joint optimality equations and a short boundary paragraph. Path initialization, contraction justification and flag definitions move to S1. Boundary triggers, LP dual conventions and the unpenalized comparison qualification move to S3. Algorithms and numerical results are unchanged.

### Section 3.4: descent and boundary certification

We shorten the convergence statement without changing its assumptions and condense the boundary explanation around the dual constraints and gap. We remove the implementation paragraph, whose working-set checks, default interval and support steps are already documented in S2. Section 4 remains unchanged for a separate editorial increment.

### Section 4: shared criterion and local experiment protocols

We reduce the opening to the comparison sequence and pooled CV criterion, retaining its equation label. Fold counts, grid calibration exceptions, preprocessing, scale calibration and test evaluation remain with the experiments that use them. We explicitly state the full-sample refit in the high-dimensional adaptive-Huber comparison. Numerical eligibility and timing details remain in the supplement. No experiment or result changes.

### Douglas–Rachford reference and parameter settings

We checked the pinned PR60 solve_R4.py against the prepared benchmark adapter. S4 now states the default relaxation 1.95 and effective step size, and distinguishes our c=1, tolerance 1e-9 and 5000-iteration budget from source defaults. The main DR citation points specifically to Combettes–Müller (2020), Section 4. The 2018 paper is cited for perspective proximal operators. No solver settings or stored timings change.

### Figures 2 and 3: placement and captions

We move the scaling figure before its results discussion and place the trajectory figure directly after the example introduction. Both use local text-page placement. We shorten the captions while retaining accuracy selection, setup exclusion, coefficient/reference encodings and the unequal-cost iteration qualification. Figure 3 uses 90 percent of text width to leave room for surrounding text. Numerical figure files are unchanged.

### R4: restored native DR iteration budget and fresh paired timings

We rerun all three methods on the same ten datasets with three timing repetitions, raising the DR limit from 5000 to the source default of 500000 iterations. We retain tolerance 1e-9, relaxation 1.95, native step size and c=1. All 30 fits for each method pass the common accuracy gates. The formerly failing n=100,p=200,seed=71 instance takes 6.57–7.03 seconds. At n=200,p=400, the fresh median times are 3.09 ms, 154.96 ms and 5453.41 ms for CD, path-following and DR. The figure now includes both datasets in every setting. Results are versioned separately in r4-dr-budget-revision, and historical timings are preserved. The already certified trajectory is unchanged and retained with provenance.
