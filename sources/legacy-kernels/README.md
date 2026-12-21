# Frozen supplementary implementation sources

These two files are byte-identical snapshots from commit
`e831854899af84e91c79ba70d308281dbfa44df2`. The recorded supplementary
adaHuber and scale-strategy comparisons predate the coefficient-first
correction. Their original manifests contain these exact source hashes.

`analysis/manuscript_results.py` checks these snapshots when validating the
historical measurements. It does not substitute current solver code or
rewrite the historical manifests. Main manuscript simulations, R4 comparisons,
applications and Adaptive Huber simulations use the corrected solver.
