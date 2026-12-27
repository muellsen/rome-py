# Full manuscript review, 23 December 2026

We reviewed the main manuscript, S1–S12, the included algorithms, numerical
controls, generated tables, and the current PDF text. We checked the principal
experimental statements against the canonical saved results and inspected the
relevant original passages in the rome, Adaptive Huber, and Combettes–Müller
papers. This report proposes local revisions. It changes no manuscript prose,
fitted estimates, timings, or solver code.

## Assessment

The scientific contribution is clear: the perspective coefficient problem
retains the exact Huber coordinate update after rescaling both its threshold
and penalty, while an explicit MM step estimates scale. The zero-scale
LAD-lasso boundary is an essential part of this construction. The present
structure supports this argument and does not need reconstruction.

The positive-scale rescaling, mean-shift majorizer, descent argument, and
conditional convergence argument are consistent. The remaining work is
chiefly numerical reporting, a few mathematical definitions, and a publication
supplement that states the final procedures without recounting their history.

## Confirmed corrections

1. **Glass CV exclusions.** Main Section 5.1, near line 971, and S5, near
   line 284, report one affected path. The current summary records 49 eligible
   penalties in each of two concomitant outer splits, numbered 01 and 03 in
   the saved files. All other paths have 50. The unresolved fold fits are
   split 01/fold 3/index 14 and split 03/fold 2/index 13, using zero-based file
   indices. Their scales are approximately 5.93e-11 and 9.53e-11 after 1011
   and 1046 sweeps. These are small-scale exits, not exhaustion of the
   20000-sweep budget. Neither affects a selected final fit. We should state
   that one penalty is excluded in each of two outer splits.

2. **Largest simulation gap bound.** S3, near line 182, gives 0.133.
   The canonical `figure1-restart-revision/accuracy.json` gives
   0.13923825812686907 for the joint path `500_500_Block-AR_77`.
   We should report 0.139, retaining the explanation that this is a bound
   on objective error, not a measured error. The accompanying 318/360 count
   remains correct. Main Section 4.1 also correctly reports 333 and 316
   strictly complete paths and 73 and 91 estimates outside tolerance.

3. **Low-dimensional algorithm attribution.** Section 4.3.1, near line
   812, contrasts the Python implementation with “the paper's LAMM method.”
   Section 5 of the original Adaptive Huber paper discusses iteratively
   reweighted least squares for the unpenalized problem and develops LAMM
   for regularized regression. We should simply state that the reported
   times concern our coordinate implementation of the stated estimator.
   This avoids implying that we timed the authors' low-dimensional routine.

4. **Scalar-root endpoint.** Supplementary Algorithm ScaleRoot permits
   t^(0)=0, but its bracket update evaluates D_q(t^(0)), although D_q is
   defined only for t>0 and its right limit is given separately. We should
   explicitly extend D_q(0)=D_q(0+), or use the right limit in that branch.
   The implementation already evaluates the finite boundary expression.
   No numerical rerun is needed for this notation correction.

5. **Normalization of the scale problem.** S6, near line 12 of
   `scale-options.qmd`, says normalization does not change the minimizing
   scale. The precise correspondence is
   argmin_sigma f_r(sigma) = M argmin_t f_q(t).
   We should state that normalization rescales the minimizing scale by M
   and preserves objective comparisons.

6. **Conflicting numerical-control symbol.** K_CV denotes the number of
   folds in the main CV definition, but denotes the 20000-sweep glass limit
   in Table S2. We should use a study-specific iteration symbol such as
   K_Glass for the latter. The row/column/fold notation also needs one
   consistent convention, since X_i, X_j and X_k currently denote rows,
   columns and training-fold matrices respectively.

## Substantive clarifications before submission

7. **R4 timing sample size after the accuracy restriction.** Section 4.2
   correctly reports 27/30 accurate DR calls and common-method eligibility.
   The three excluded calls are repetitions of the same dataset at
   n=100, p=200, seed 71. Thus that setting's displayed median and range
   use three timing repeats from one independent dataset, not two. We should
   identify the dimensions in the main text and explain this in Figure 2's
   caption. This is a limited scaling demonstration, rather than evidence
   about typical runtime over a broad population of designs.

8. **Derivation of the boundary lower bound.** The dual constraints in
   Section 3.4 and S3 are correct. A short derivation would make the
   certificate self-contained. For |v_i| <= rho, the Huber conjugate gives

   sigma h_rho(r_i/sigma) >= v_i r_i - sigma v_i^2/2.

   Consequently, including the closed boundary,

   F(beta,sigma) >= y^T v/n
     + sigma(a - ||v||_2^2/(2n))
     + lambda0 ||beta||_1 - beta^T X^T v/n.

   The stated scale-ball and coefficient constraints make the last two
   terms nonnegative. An unpenalized intercept adds 1^T v=0. This proves
   the lower-bound claim directly, without requiring an additional
   convergence claim or an assertion of strong duality.

9. **Riboflavin prediction metrics.** Both reported metrics agree with the
   saved predictions. Their denominators differ. We should define
   R_test^2 = 1 - SSE_test / sum_test(y_i - mean_test(y))^2
   alongside normalized MSE = SSE_test / (n_test s_train^2).
   The implied test population variance divided by the training sample
   variance is approximately 2.242. This explains why normalized MSE can
   exceed one while held-out R^2 remains positive. The selected penalties,
   supports, scales, and AMP agreement values agree with the saved results.
   We should also link the separate AMP penalty explicitly through
   lambda0 = 0.61780 Lambda_joint = 0.34316.

10. **Computing environment and timing scope.** The manuscript distinguishes
    CPU from wall-clock time, excludes preparation where stated, and
    acknowledges compiled versus interpreted iterations. It does not give
    a compact computing-environment description. The main run manifests
    record macOS 15.7.9 x86_64, Python 3.12.13, NumPy 2.4.2,
    Numba 0.66.0, SciPy 1.17.1, and single-thread settings. We should add
    the recorded versions and verify the benchmark hardware from original
    run records rather than infer it from the computer used for editing.
    The archived native Adaptive Huber selection times should retain their
    present qualification and should not support a precise fresh-run
    selection-speed ratio.

11. **Figure 1 difficult paths.** The treatment of incomplete fits is now
    explicit and the counts are current. The manuscript still offers little
    explanation of the slow positive-scale cells after excluding LAD time.
    We should summarize their saved sweep counts and exit reasons before
    assigning a cause. The high-dimensional Adaptive Huber discussion already
    separates selection work from one final fit appropriately. We should
    preserve that distinction and avoid equating fast final fitting with a
    uniformly fast regularization path.

12. **Reproducibility and AMP access.** The abstract names rome-py, but
    the main manuscript gives no repository link or concise code/data
    availability statement. We should connect the package, its
    FastHuberCD estimator, analysis scripts, and frozen display archive in
    one short statement. The private AMP source remains a separate access
    issue. Regenerating a figure from frozen results and rerunning AMP are
    different reproduction tasks. We need an explicit reviewer-access
    arrangement or a redistributable implementation before claiming that
    the entire application can be rerun from public materials.

## Focused editorial revisions

- **Abstract.** We should write “We compare Concomitant CD with
  path-following and Douglas–Rachford splitting” to identify all comparators.
- **Introduction.** The contribution and mean-shift motivation are now
  connected. We should preserve this structure and remove only local
  repetition of retaining exact coefficient updates.
- **Section 3.** We should retain the current order: original coordinate
  method, scale majorization, combined algorithm, then descent and boundary
  solutions. The convergence hypotheses should remain explicit. They do
  not establish convergence of the screened, polished, finite-budget
  implementation or paths that reach zero scale.
- **Discussion.** Its main interpretations are appropriately restrained.
  The grouped-scale paragraph is a proposed extension with an explicit
  implementation limitation. We should leave it as such and keep the
  deferred pilot results out of the empirical claims.
- **Supplement.** S1, S3–S5 and S11 still contain development-history
  language such as “predates the full-grid rerun,” “previously recorded,”
  “we recompute,” and references to earlier archived experiments. We should
  replace these locally with the final protocol. Source identities and
  historical qualifications that affect interpretation must remain.
- **Redundant supplemental experiment.** The four-dataset fixed/joint
  timing table in S4 adds limited information beyond Figure 1. Removing
  it from the submission PDF is a reasonable optional reduction, while
  retaining the records in the repository. This is a scope decision,
  not a correction.
- **Terminology.** We should replace “proxs” with “proximal operators”
  in S6. Native adaHuber's tau/rho should consistently be described as a
  rescaled threshold under the stated convention, not a verified noise-scale
  estimate. The main text already makes the important statistical distinction.
- **Notation.** A compact declaration of predictor rows, predictor columns
  and fold matrices would remove several ambiguities. We should reserve
  alpha for elastic-net mixing, as already done in Algorithm 4, and avoid
  further unnecessary renaming of local scalar variables.

## Checks that support retaining the current material

- All 25 canonical numerical and display provenance manifests passed
  verification against their recorded inputs and source dependencies.
- All 85 displayed equations in the reviewed source files have equation
  labels. No duplicate equation, figure or table identifiers were found.
  All source cross-references resolve, and all cited bibliography keys exist.
- The original rome objective, elastic-net normalization and four simulation
  constructions agree with the inspected original source. The 10-replication
  adaptation and the path indexing are explicitly declared.
- The joint coefficient rescaling uses both delta=rho sigma and
  eta=sigma lambda0, while lambda0 remains fixed in the perspective objective.
- The mean-shift scale majorizer retains a sigma. Its positive MM minimizer
  and its zero-residual contraction give the stated descent.
- Algorithm 3 scans sorted event pairs once, resolving the earlier quadratic
  complexity issue. Zero design entries are excluded from the event list.
- Algorithm 2 updates coefficients before the MM scale block and does not
  retain the earlier residual-based early-break trap. A zero-scale candidate
  remains distinct from a certified joint solution.
- S9 treats the zero-residual limiting state through the post-update scale
  or a strictly decreasing contraction. The boundedness and uniqueness
  assumptions are stated conditionally and do not imply a general rate.
- S10 uses the correct elastic-net conjugate and distinguishes its boundary
  dual from the lasso coefficient box. All reported experiments retain alpha=1.
- The high-dimensional support outlier is disclosed, with supplementary
  medians and quartiles. The main table's mean and standard deviation are
  not transcription errors.
- The riboflavin refinement indices are consistent with the one-based
  mathematical grid. The original software indices 34 and 15 correspond
  to k_fixed=35 and k_joint=16. The 121 positions, independent penalty
  selection, and correlation filtering should be retained.

## Suggested next increment

We first correct the confirmed numerical reporting in S3 and the two glass
paragraphs. We then handle the algorithm definitions and boundary derivation
as a separate mathematical increment, followed by the experimental
clarifications and a local supplement edit. No new simulation is required
for the confirmed corrections above.
