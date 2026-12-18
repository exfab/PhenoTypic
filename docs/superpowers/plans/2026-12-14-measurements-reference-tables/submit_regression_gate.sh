#!/bin/bash
# Submit a measurements-reference-tables regression gate as a 24-way sharded array
# against a worktree detached at one commit.
#
#   bash submit_regression_gate.sh <SHA> <LABEL> [PARTITION] [THROTTLE]
#
# Run it at the branch head and at the base (b84927738), then compare the two
# failing-name sets with
# ../2026-09-03-cli-gui-state-tracking/collect_results.py --baseline.
#
# Adapted from ../2026-09-25-measurement-categories/submit_regression_gate.sh. The
# differences: the source worktree is this branch's, and the partition and the
# array throttle are arguments. On `exfab` the account cap is 32 CPUs, so a
# throttle of 3 (3 x 8 = 24) leaves room for one 8-CPU docs build beside it.
set -euo pipefail

SHA_IN=${1:?usage: submit_regression_gate.sh <SHA> <LABEL> [PARTITION] [THROTTLE]}
LABEL=${2:?usage: submit_regression_gate.sh <SHA> <LABEL> [PARTITION] [THROTTLE]}
PARTITION=${3:-short}
THROTTLE=${4:-24}
REPO=/bigdata/exfab/anguy344/PhenoTypic
SRC_WORKTREE="${REPO}/.claude/worktrees/docs-dvc-measurements"
HARNESS="${SRC_WORKTREE}/docs/superpowers/plans/2026-09-03-cli-gui-state-tracking"
GATE_ROOT=/bigdata/exfab/anguy344/gate-worktrees
LOG_DIR=/bigdata/exfab/anguy344/slurm_logs

ACCOUNT=()
[[ "$PARTITION" == exfab ]] && ACCOUNT=(--account=exfab)

SHA=$(git -C "$SRC_WORKTREE" rev-parse "$SHA_IN")
SHORT=$(git -C "$SRC_WORKTREE" rev-parse --short "$SHA")
WORKTREE="${GATE_ROOT}/mtab-${LABEL}-${SHORT}"
mkdir -p "$GATE_ROOT" "$LOG_DIR"

echo "=== ${LABEL}: ${SHA} -- $(git -C "$SRC_WORKTREE" log -1 --format=%s "$SHA")"
echo "    worktree: ${WORKTREE}   partition: ${PARTITION}   throttle: ${THROTTLE}"

if [[ -d "$WORKTREE" ]]; then
    echo "reusing existing gate worktree"
else
    git -C "$REPO" worktree add --detach "$WORKTREE" "$SHA"
fi

(cd "$WORKTREE" && uv sync --group dev --group test-qt \
    --extra gui --extra napari --extra tune --extra topology)

RESOLVED=$(cd "$WORKTREE" && uv run python -c "import phenotypic; print(phenotypic.__file__)")
case "$RESOLVED" in
    "$WORKTREE"/*) echo "provenance OK: ${RESOLVED}" ;;
    *) echo "ABORT: phenotypic resolves outside ${WORKTREE}: ${RESOLVED}" >&2; exit 3 ;;
esac

# 8 CPUs is the floor: one test spawns 8 processes against a 20 s join.
ARRAY_ID=$(sbatch --parsable --partition="$PARTITION" "${ACCOUNT[@]}" \
    --cpus-per-task=8 --array="0-23%${THROTTLE}" --job-name="mtab-${LABEL}" \
    --export=ALL,WORKTREE="$WORKTREE" "${HARNESS}/regression_shard.sbatch" 2>&1)
[[ "$ARRAY_ID" =~ ^[0-9]+$ ]] || { echo "SUBMIT FAILED: ${ARRAY_ID}" >&2; exit 1; }

CLEANUP_ID=$(sbatch --parsable --partition="$PARTITION" "${ACCOUNT[@]}" \
    --dependency=afterany:"$ARRAY_ID" \
    --export=ALL,WORKTREE="$WORKTREE",REPO="$REPO",ARRAY_ID="$ARRAY_ID" \
    "${HARNESS}/regression_cleanup.sbatch" 2>&1)
[[ "$CLEANUP_ID" =~ ^[0-9]+$ ]] || { echo "SUBMIT FAILED (cleanup): ${CLEANUP_ID}" >&2; exit 1; }

echo "array: ${ARRAY_ID}   finalizer: ${CLEANUP_ID}"
echo "junit: ${LOG_DIR}/junit_${ARRAY_ID}_*.xml"
scontrol show job "$ARRAY_ID" | grep -oE 'JobState=[^ ]+|Reason=[^ ]+' | sort -u
