# Revision following the supplied peer-review report

The report is a set of recommendations, not verified findings. We checked its
claims against the manuscript, numerical drivers and implementation.

- **A. Scale and adaptive robustness.** The Discussion now distinguishes
  Gaussian-calibrated concomitant scale from an adaptive robustification
  threshold. Our Adaptive Huber multiplier is selected by CV, not by direct
  minimization of a theoretical risk bound. We do not assert a general
  contamination-versus-heavy-tail ordering. The high-dimensional comparison
  applies the paper's general tuning rule to infinite-variance t(1.5) noise,
  where the preliminary response standard deviation can be unstable. Bounded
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
