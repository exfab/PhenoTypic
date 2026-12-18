#!/bin/bash
#SBATCH --job-name=meas-tables-docs
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/bigdata/exfab/anguy344/slurm_logs/meas-tables-docs_%j.log
# Build the Sphinx docs for the measurements-reference-tables change (plan Task 6).
# Notebooks are NOT executed (-D nbsphinx_execute=never). Pass WORKTREE=<tree> via --export;
# output goes to <tree>/docs/_build/measurements-tables (gitignored). Read the HTML afterwards:
# an exit code of 0 is not evidence that the pages, the drawer data or the badge anchors rendered.
# The warning list at the end is what the plan's Step 2 gates on.
set -euo pipefail
WORKTREE=${WORKTREE:?set WORKTREE}
OUT=docs/_build/measurements-tables
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
echo "Date: $(date -Is)  Node: $(hostname -s)  Job: ${SLURM_JOB_ID}  Tree: ${WORKTREE}"
cd "$WORKTREE"
echo "Commit: $(git rev-parse --short HEAD)"
WARN="$OUT.warnings.txt"
mkdir -p "$(dirname "$WARN")"
status=0
PHENOTYPIC_DOCS_BUILD=1 uv run --group docs sphinx-build -b html \
    -j "$SLURM_CPUS_PER_TASK" -D nbsphinx_execute=never -w "$WARN" \
    docs/source "$OUT" || status=$?
echo "sphinx-build exit: ${status}"
echo "Warnings total: $(grep -c . "$WARN" || true)"
echo "Warnings touching this change:"
grep -E "measurements_ref|_overview_prose|measurement-(tiers|classification|categories)|myst\.header|measurements-table|dvc\.md|rembi_metadata|measurement_metrics_biological_meaning" "$WARN" || echo "  (none)"
exit "$status"
