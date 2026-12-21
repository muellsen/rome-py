PYTHON ?= python3
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export MPLCONFIGDIR ?= /tmp/concomitant-huber-mpl
.PHONY: sources optional-amp-check report check smoke pilot r4 r4-scaling rome-reference rome-validation rome-full diagnostics amp convergence tables manuscript pdf
sources:
	$(PYTHON) analysis/fetch_sources.py
optional-amp-check:
	$(PYTHON) analysis/check_optional_amp.py
report:
	$(PYTHON) analysis/record_primary_report.py
check:
	$(PYTHON) -m unittest discover -s tests -v
smoke:
	$(PYTHON) analysis/pipeline.py smoke
pilot:
	$(PYTHON) analysis/small_scale_experiment.py
r4:
	$(PYTHON) analysis/r4_benchmark.py
r4-scaling:
	$(PYTHON) analysis/r4_path_scaling.py
rome-reference:
	$(PYTHON) analysis/install_rome_reference.py
rome-validation:
	$(PYTHON) analysis/rome_paper_experiment.py
	$(PYTHON) analysis/assemble_path_report.py
rome-full:
	$(PYTHON) analysis/rome_paper_experiment.py --full
diagnostics: optional-amp-check
	$(PYTHON) analysis/convergence_amp_experiment.py
amp: optional-amp-check
	$(PYTHON) analysis/amp_source_protocol.py
convergence: optional-amp-check
	$(PYTHON) analysis/rome_convergence.py
tables:
	$(PYTHON) analysis/assemble_tables.py
manuscript: figures
	$(PYTHON) analysis/render_optimized.py html
pdf: figures
	$(PYTHON) analysis/render_optimized.py pdf

.PHONY: audit-paths audit-report
audit-paths:
	$(PYTHON) analysis/audit_incomplete_paths.py

audit-report:
	quarto render analysis/incomplete-path-audit.qmd --profile audit --to html
	$(PYTHON) analysis/audit_incomplete_paths.py --record-report

.PHONY: revision-timings revision-r4 revision-real revision-figures algorithm-template
algorithm-template:
	$(PYTHON) analysis/fetch_algorithm_template.py
revision-timings:
	$(PYTHON) analysis/revision_rome_parallel.py
revision-r4:
	$(PYTHON) analysis/revision_r4.py
revision-real:
	$(PYTHON) analysis/revision_real_parallel.py
revision-figures:
	$(PYTHON) analysis/revision_assemble.py

.PHONY: revision-amp
revision-amp: optional-amp-check
	$(PYTHON) analysis/revision_amp.py

.PHONY: optimized-cv optimized-pilot optimized-validation optimized-figures
optimized-cv:
	$(PYTHON) analysis/optimized_real_parallel.py
optimized-pilot:
	$(PYTHON) analysis/optimization_pilot.py
optimized-validation:
	$(PYTHON) analysis/optimized_timing_validation.py
optimized-figures:
	$(PYTHON) analysis/optimized_assemble.py

.PHONY: python-scale-timing
python-scale-timing:
	$(PYTHON) analysis/python_scale_timing.py

.PHONY: scale-strategies
scale-strategies:
	$(PYTHON) analysis/scale_strategy_comparison.py

.PHONY: scale-path-benchmark
scale-path-benchmark:
	$(PYTHON) analysis/scale_path_benchmark.py
	$(PYTHON) analysis/scale_path_report.py

.PHONY: figure1-complete
figure1-complete:
	$(PYTHON) analysis/figure1_complete.py
	$(PYTHON) analysis/figure1_accuracy.py
	$(PYTHON) analysis/optimized_assemble.py

.PHONY: implementation-audit
implementation-audit:
	$(PYTHON) analysis/implementation_audit.py
	quarto render analysis/implementation-audit.qmd --to html
	$(PYTHON) analysis/implementation_audit.py --record-html

.PHONY: adahuber-reference adahuber-comparison
adahuber-reference:
	$(PYTHON) analysis/install_adahuber_reference.py
adahuber-comparison:
	$(PYTHON) analysis/adahuber_benchmark.py

.PHONY: figures
figures:
	$(PYTHON) analysis/paper_figures.py

.PHONY: riboflavin
riboflavin: optional-amp-check
	$(PYTHON) analysis/riboflavin_application.py

.PHONY: adaptive-huber-example
adaptive-huber-example:
	$(PYTHON) analysis/adaptive_huber_example.py

.PHONY: adaptive-huber-highdim
adaptive-huber-highdim:
	$(PYTHON) analysis/adaptive_huber_highdim.py

.PHONY: revision-r4-pr60
revision-r4-pr60:
	$(PYTHON) analysis/fetch_classo_pr60.py
	$(PYTHON) analysis/audit_r4_pr60.py
	$(PYTHON) analysis/revision_r4_pr60.py

.PHONY: riboflavin-prediction
riboflavin-prediction:
	$(PYTHON) analysis/riboflavin_prediction.py

.PHONY: adaptive-huber-calibrated
adaptive-huber-calibrated:
	$(PYTHON) analysis/adaptive_huber_calibrated.py
	$(PYTHON) analysis/audit_adaptive_calibration.py

.PHONY: adaptive-huber-software
adaptive-huber-software:
	$(PYTHON) analysis/fetch_ilamm_reference.py
	$(PYTHON) analysis/adaptive_huber_software.py
	$(PYTHON) analysis/audit_adaptive_software.py

.PHONY: riboflavin-extended
riboflavin-extended:
	$(PYTHON) analysis/riboflavin_cv_extended.py
	$(PYTHON) analysis/audit_riboflavin_cv_extended.py
	$(PYTHON) analysis/riboflavin_prediction_extended.py

.PHONY: riboflavin-refined
riboflavin-refined: riboflavin-extended
	$(PYTHON) analysis/riboflavin_cv_refined.py
	$(PYTHON) analysis/audit_riboflavin_cv_refined.py
	$(PYTHON) analysis/riboflavin_prediction_refined.py

.PHONY: native-ilamm-reference native-ilamm-pilot
native-ilamm-reference:
	$(PYTHON) analysis/install_ilamm_reference.py

native-ilamm-pilot: native-ilamm-reference
	$(PYTHON) analysis/native_ilamm_pilot.py

.PHONY: native-adaptive-comparison
native-adaptive-comparison: analysis/outputs/ilamm-install.provenance.json
	$(PYTHON) analysis/native_adaptive_comparison.py

analysis/outputs/ilamm-install.provenance.json:
	$(PYTHON) analysis/install_ilamm_reference.py

.PHONY: paper-archive paper-from-archive
paper-archive:
	$(PYTHON) analysis/paper_archive.py create
paper-from-archive:
	$(PYTHON) analysis/paper_archive.py rebuild

.PHONY: adaptive-restart adaptive-restart-tables
adaptive-restart: analysis/outputs/ilamm-install.provenance.json
	$(PYTHON) analysis/adaptive_restart_revision.py
	$(PYTHON) analysis/adaptive_lowdim_restart_revision.py

adaptive-restart-tables:
	$(PYTHON) analysis/adaptive_restart_display.py
