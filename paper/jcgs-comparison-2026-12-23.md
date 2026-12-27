# Comparison with software-supported JCGS papers

We used three related papers as editorial references. We read their method,
numerical-assessment and application sections rather than relying on abstracts.
The comparison concerns exposition, not equivalence of the statistical problems.

| Paper and accessible source | Relevant editorial choice | Application to this draft |
|:--|:--|:--|
| Yoon, Müller and Gaynanova (2021), [Fast computation of latent correlations](https://arxiv.org/abs/2006.13875), Sections 4–5 | Accuracy is assessed before speed. Grid construction and additional variable-type cases are placed in supplementary material. The paper links the method to its software and a reproducible workflow. | We retain the objectives, penalty paths, accuracy assessment and principal results. Fold-calibration mechanics and detailed solver controls belong in the supplement. This remains the primary writing-style reference. |
| Gaines, Kim and Zhou (2018), [Algorithms for Fitting the Constrained Lasso](https://hua-zhou.github.io/media/pdf/GainesKimZhou08CLasso.pdf), Sections 4–6 | The numerical section states settings needed to interpret timing, including stopping tolerances. Applications introduce the data problem and purpose. Further examples and evaluation details are supported by appendix material. Open implementations are provided in SparseReg and ConstrainedLasso. | We retain accuracy requirements and qualifications affecting timing fairness. We move exit-reason breakdowns and implementation mechanics to the supplement, while opening each application with its scientific task. |
| Yi and Huang (2017), [Semismooth Newton Coordinate Descent Algorithm for Elastic-Net Penalized Huber Loss Regression and Quantile Regression](https://doi.org/10.1080/10618600.2016.1256816), Sections 5–6 and appendices, read in the [author manuscript](https://arxiv.org/pdf/1509.02957) | Numerical accuracy and runtime are evaluated explicitly. The real-data example opens with the modelling comparison and its biological target. Derivations and theoretical supporting material are collected in appendices. The method is implemented in hqreg. | We preserve the distinction between algorithmic accuracy, timing and predictive performance. Applications begin with what we predict and compare, followed by data dimensions, selection and results. |

These papers retain substantial computational content where it is central to
the contribution. They do not support removing all numerical settings from
the main text. Our revision therefore keeps the two computational comparisons,
the model-generating formulas, explicit penalty paths, selection criterion,
accuracy qualifications and substantive application results.

We moved the following details to the existing supplement sections:

- S1: foldwise calibration, return to the original response scale, and
  numerical eligibility for model selection.
- S3: the breakdown of simulation exits at the sweep limit or near zero scale.
- S5: glass standardization and refitting mechanics, and the riboflavin
  test/training variance comparison.
- S11: the number of training-fold fits and candidate penalty–threshold pairs.

The main application section now begins with the effect of joint scale
estimation on prediction and variable selection. Glass begins with prediction
of PbO concentration. Riboflavin begins with prediction of production from
gene expression. Model definitions, data citations and the distinction between
prediction and AMP solver agreement are preserved.
