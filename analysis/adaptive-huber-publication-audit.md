# Adaptive Huber: original-publication provenance audit

Status: exact experiment scripts and executable version not yet established.
The main-text Python comparisons are exploratory estimator reimplementations,
not native-runtime comparisons with the original publication code. They do
not fulfill the requested original-code benchmark.

## Verified primary evidence

- Sun, Zhou and Fan, Adaptive Huber Regression, JASA 2020, Section 5 describes
  LAMM. Section 6.1 chooses threshold and regularization constants by three-fold
  CV from {0.5, 1, 1.5}. The NCI-60 example uses ten-fold CV for both parameters.
  The supplied published PDF and arXiv v2 source agree on these statements.
- Original source archive: https://arxiv.org/src/1706.06991v2. It contains
  AdapHuber.tex, five figure PDFs and smile.sty. No numerical scripts occur
  in that archive. The supplement described in the article supplies theory
  and proofs. This does not establish that no scripts are available elsewhere.
- Qiang Sun's author-maintained code page links I-LAMM to this JASA article:
  https://sites.google.com/view/qsun/code. It explicitly distinguishes that
  CV-based software from the tuning-free tfHuber procedure.
- Historical I-LAMM commit c986f098ef09cad09537cdffe05bc9295e88ae24, dated
  2018-12-30, cites Adaptive Huber Regression as JASA, to appear. Its README
  says both lambda and tau are calibrated by CV. Its tree contains an R/C++
  package but no experiment scripts. No commit predates the arXiv v2 date
  2018-10-10 in the repository history returned by GitHub. This contemporary
  package is relevant evidence, not proof of the exact simulation implementation.
- Wen-Xin Zhou's current publication page instead links adaHuber. A current
  author link does not establish what was used for the historical simulations.
- The 2022 I-LAMM default-grid Python translation currently used in Table 2
  does not verify the published calibration or native runtime.

## Required before replacing the comparison

We need a traceable original replication archive, or author confirmation of
the original functions, version and calibration. We then run unchanged author
code with the original tuning scheme on the declared ten paired datasets,
recording native fitting and selection times separately. We do not substitute
a later tuning-free method or silently alter the printed penalty formula.
No messages to the authors have been sent.

## Focused source inspection, 17 December 2026

We inspected the actual C++ and exported R functions at the pinned 2018
commit, not just package metadata. Both files are retained with checksums
in the source registry.

1. Section 5 of the original paper distinguishes the unpenalized problem,
   for which it mentions iteratively reweighted least squares, from the
   regularized problem, for which it develops LAMM. This passage does not
   identify the exact routine used for the published low-dimensional table.
2. The historical `ncvxHuberReg` implements the averaged Huber loss and
   accepts explicit lambda and tau. Its default penalty is SCAD, so the
   sparse convex comparison requires `penalty="Lasso"`.
3. Crucially, `lambda <= 0` triggers an automatic positive penalty in that
   public fitter. Calling it with `lambda=0` does not reproduce the
   unpenalized example. We must not use that call as the low-dimensional
   publication baseline.
4. The historical CV routine defaults to 30 score-based penalties and five
   preliminary-residual-MAD-based thresholds. These defaults differ from
   the three-constant calibration described in Section 6.1. Thus even the
   contemporary package does not determine the original simulation settings.

The next required evidence is the original numerical scripts, or author
confirmation of the unpenalized routine and high-dimensional penalty grid.
No manuscript tables, solver sources or experimental results were changed
in this inspection. No author has been contacted.

## Declared comparison agreed with the user, 17 December 2026

The user chose an explicit available-code comparison rather than waiting
for the historical simulation scripts. The high-dimensional benchmark uses
unchanged author-linked I-LAMM 1.0.0 at revision `74398b6`, with its software
grid construction and the Lasso option. Ten saved datasets are paired with
Concomitant CD using the native contiguous folds. We report native timings
and independently check selected fits. This resolves the code-choice question
for this declared comparison. It does not establish exact reproduction of
the publication's simulation scripts. The low-dimensional comparison remains
separate and uses our stated implementation of the paper's calibration.
