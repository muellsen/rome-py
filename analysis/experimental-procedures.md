# Experimental procedure audit

This audit links the common presentation in Sections 4 and 5 to the actual
saved protocols. The R4 comparison has been rerun against the pinned merged
c-lasso PR60 source. The other numerical experiments retain their saved
fits, folds, preprocessing and tuning grids.

| Study | Data and dimensions | Preprocessing | Selection | Evaluation |
|:--|:--|:--|:--|:--|
| Fixed-scale/concomitant timing | Four original designs, n,p in {100,500,1000}, ten datasets per setting | No intercept or standardization | No CV. All 100 prescribed penalties from the original script | Huber CPU and LAD CPU separately, with original-objective accuracy checks |
| R4 solvers | Gaussian design, n=50,100,200 at p=2n and p=100,200,400 at n=100, two datasets per distinct setting | Center and population-standardize predictors, no intercept | No CV. Penalty is 0.6 times the stated initial-scale score maximum | Prepared wall time at a common objective, three repeats, common accuracy requirements |
| Adaptive Huber, low dimension | n=100,p=5, ten datasets for each of three noise laws | No intercept or predictor standardization | Three-fold pooled prediction MSE selects c_tau in {.5,1,1.5} for Adaptive Huber. Unpenalized Concomitant CD and OLS have no CV-selected parameter | Coefficient error, median final-fit CPU of five repeats, CV CPU separately |
| Adaptive Huber, high dimension | n=500,p=1000, t(1.5), ten datasets | No intercept or predictor standardization | Same three folds for both methods. Concomitant CD uses twenty-one null-relative penalties from 1 to .01. Adaptive Huber uses the I-LAMM default constructions: thirty penalties and five residual-MAD threshold factors. Preliminary Lasso calibration is repeated within each outer training fold. All calibrations are training-only | Coefficient error, prediction error against the true mean on 1000 independent test rows, sparsity, final-fit and CV CPU |
| Glass | n=180,p=486, ten 120/60 outer splits | Training-only predictor and response centering and population SDs. Unpenalized fitted intercept | Five-fold pooled prediction MSE, fifty null-relative penalties from 1 to .001, separately calibrated to each method | Outer-test MSE divided by outer-training response variance, sparsity |
| Riboflavin | n=71,p=4088, one 57/14 outer split, 500 retained genes | Training-only greedy decorrelation, predictor population SDs, response sample SD, mean centering with no extra fitted intercept | Five-fold pooled prediction MSE, twenty-one null-relative penalties from 1 to .3. Fixed and concomitant models select separate minimum-CV penalties without any AMP condition. The previous common penalty remains a separate solver example | Held-out prediction, sparsity, separate common-objective solver accuracy and final-fit CPU |

For all CV-selected fits, the candidate denotes a relative grid position
(and an Adaptive Huber threshold constant), not a single absolute penalty
copied across folds. Absolute penalties and thresholds are recalibrated using
the relevant training observations. The selected candidate is recalibrated
and fitted on the entire training sample. Validation predictions are on the
original response scale. Held-out responses do not enter selection.

The null model in Glass optimizes an unpenalized intercept and, for
Concomitant CD, scale. The riboflavin model uses prior mean centering and
no additional fitted intercept. Its null anchor fixes the centered
coefficient vector at zero and estimates scale for Concomitant CD.
This is a genuine difference in model specification, now stated explicitly.

AMP is not independently cross-validated and does not restrict the selected
prediction models. The revised penalty-based AMP routine is checked at the
unrestricted concomitant CV penalty and at the previous common penalty.
It overflows at the former and agrees with Concomitant CD at the latter.
The common-penalty example is solely a numerical comparison. The current
prediction comparison uses the unrestricted minimum-CV concomitant fit.

Sources: `analysis/figure1_complete.py`, `analysis/revision_r4_pr60.py`, `analysis/classo_pr60.py`,
`analysis/adaptive_huber_example.py`, `analysis/adaptive_huber_software.py`,
`analysis/optimized_real_data.py`, `analysis/riboflavin_prediction.py`,
`src/concomitant_huber/model_selection.py`, and their recorded configurations.
