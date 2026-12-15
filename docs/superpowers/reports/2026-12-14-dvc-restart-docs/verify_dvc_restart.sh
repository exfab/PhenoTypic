#!/usr/bin/env bash
# Check the DVC recipes in docs/source/how_to/pages/dvc.md ("Change the
# pipeline") against real DVC with two synthetic plates. Each scenario runs in its
# own fresh git+DVC project, and the script prints one PASS/FAIL line per claim.
#
# Usage: [ONLY=S1|S2|S3|S4] verify_dvc_restart.sh <phenotypic checkout> <work dir on shared storage>
# Submit it as a Slurm job (it runs about ten PhenoTypic invocations).
set -uo pipefail

REPO=$(cd "$1" && pwd)
WORK=$2
DVC_VERSION=3.67.1
DVC=(uvx --from "dvc==${DVC_VERSION}" dvc)
export UV_PROJECT="$REPO"            # every `uv run` in a stage resolves PhenoTypic's env
FAILED=0

say()  { printf '\n=== %s\n' "$*"; }
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILED=1; }
tables() { ls -1 "$1"/out/results/ds/zarr/plate_1.ome.zarr/tables 2>/dev/null | grep -c '^[0-9]' ; }

make_project() {  # make_project <dir> <dvc.yaml body>
    rm -rf "$1"; mkdir -p "$1/data/ds"; cd "$1" || exit 1
    git init -q && git config user.email v@example.invalid && git config user.name verify
    "${DVC[@]}" init -q
    uv run --project "$REPO" python - <<'PY'
from PIL import Image as PILImage
from phenotypic import ImagePipeline
from phenotypic.data import load_synth_yeast_plate
from phenotypic.detect import OtsuDetector
from phenotypic.measure import MeasureSize
pixels = load_synth_yeast_plate().rgb[:].astype("uint8")
for i in (1, 2):
    PILImage.fromarray(pixels).save(f"data/ds/plate_{i}.tif")
pipe = ImagePipeline(name="verify", ops={"detect": OtsuDetector()}, meas={"size": MeasureSize()})
open("pipeline.pht-pipe.json", "w").write(pipe.to_json())
PY
    printf '%s\n' "$2" > dvc.yaml
    printf 'out/\n' > .gitignore
    git add -A && git commit -qm init
}

STAGE_OUTS='    outs:
      - out/deliverables: {persist: true}
      - out/results: {persist: true}
      - out/.phenotypic: {persist: true}
metrics:
  - out/deliverables/metrics.json'
CMD='uv run python -m phenotypic -i data -o out -p pipeline.pht-pipe.json --njobs 2'
SET_PARAM="pipeline.pht-pipe.json:pipe_cfgs.detect.params.ignore_zeros=true"

# ---------------------------------------------------------------------------
only() { [ -z "${ONLY:-}" ] || [ "$ONLY" = "$1" ]; }

if only S1; then
say "S1: plain stage, then dvc exp run -S on the pipeline"
make_project "$WORK/s1" "stages:
  run:
    cmd: $CMD
    deps: [data]
    params:
      - pipeline.pht-pipe.json:
$STAGE_OUTS"
"${DVC[@]}" repro > repro.log 2>&1 && pass "S1 first dvc repro exits 0" || { fail "S1 first dvc repro"; tail -20 repro.log; }
git add -A && git commit -qm run1
"${DVC[@]}" exp run -S "$SET_PARAM" > exp.log 2>&1; rc=$?
[ $rc -ne 0 ] && pass "S1 exp run -S fails (rc=$rc)" || fail "S1 exp run -S unexpectedly succeeded"
grep -q 'Pipeline contents changed' exp.log && pass "S1 failure is 'Pipeline contents changed'" || { fail "S1 refusal text missing"; tail -20 exp.log; }

fi

# ---------------------------------------------------------------------------
if only S2; then
say "S2: --restart always in the stage command"
make_project "$WORK/s2" "stages:
  run:
    cmd: $CMD --restart
    deps: [data]
    params:
      - pipeline.pht-pipe.json:
$STAGE_OUTS"
"${DVC[@]}" repro > repro.log 2>&1 && pass "S2 first dvc repro with --restart on a missing out exits 0" || { fail "S2 first repro"; tail -20 repro.log; }
git add -A && git commit -qm run1
"${DVC[@]}" exp run -S "$SET_PARAM" > exp.log 2>&1 && pass "S2 exp run -S succeeds" || { fail "S2 exp run -S"; tail -20 exp.log; }
n=$(tables "$WORK/s2"); [ "$n" = 2 ] && pass "S2 store holds 2 table folders after a pipeline change" || fail "S2 table folders = $n"
before=$(stat -c %Y out/results/ds/zarr/plate_1.ome.zarr/zarr.json)
cp data/ds/plate_1.tif data/ds/plate_3.tif; sleep 2
"${DVC[@]}" repro > add.log 2>&1 && pass "S2 repro after adding an image exits 0" || { fail "S2 repro after add"; tail -20 add.log; }
after=$(stat -c %Y out/results/ds/zarr/plate_1.ome.zarr/zarr.json)
[ "$after" != "$before" ] && pass "S2 adding one image re-processed an existing image (plate_1 rewritten)" \
                          || fail "S2 plate_1 was not rewritten (restart cost claim wrong)"

fi

# ---------------------------------------------------------------------------
if only S3; then
say "S3: restart only on demand, through a params.yaml flag"
make_project "$WORK/s3" "stages:
  run:
    cmd: $CMD \${run.restart}
    deps: [data]
    params:
      - pipeline.pht-pipe.json:
      - run.restart
$STAGE_OUTS"
printf 'run:\n  restart: ""\n' > params.yaml && git add params.yaml && git commit -qm params
"${DVC[@]}" repro > repro.log 2>&1 && pass "S3 first dvc repro with an empty flag exits 0" || { fail "S3 first repro"; tail -20 repro.log; }
git add -A && git commit -qm run1
"${DVC[@]}" exp run -S "$SET_PARAM" -S 'run.restart=--restart' > exp.log 2>&1 && pass "S3 exp run -S pipeline + -S run.restart=--restart succeeds" || { fail "S3 exp run"; tail -20 exp.log; }
n=$(tables "$WORK/s3"); [ "$n" = 2 ] && pass "S3 store holds 2 table folders" || fail "S3 table folders = $n"
reset_before=$(stat -c %Y out/results/ds/zarr/plate_1.ome.zarr/zarr.json); sleep 2
"${DVC[@]}" exp run -S 'run.restart=""' > back.log 2>&1 && pass "S3 resetting the flag re-runs as a plain continuation (exit 0)" || { fail "S3 reset"; tail -20 back.log; }
[ "$(stat -c %Y out/results/ds/zarr/plate_1.ome.zarr/zarr.json)" = "$reset_before" ] && pass "S3 the reset run re-processed nothing (plate_1 untouched)" \
                                                                                   || fail "S3 the reset run rewrote plate_1"
before=$(stat -c %Y out/results/ds/zarr/plate_1.ome.zarr/zarr.json)
cp data/ds/plate_1.tif data/ds/plate_3.tif; sleep 2
"${DVC[@]}" exp run > add.log 2>&1 && pass "S3 repro after adding an image exits 0" || { fail "S3 add"; tail -20 add.log; }
after=$(stat -c %Y out/results/ds/zarr/plate_1.ome.zarr/zarr.json)
[ "$after" = "$before" ] && pass "S3 adding one image left existing stores alone (incremental)" \
                         || fail "S3 plate_1 was rewritten"
[ -d out/results/ds/zarr/plate_3.ome.zarr ] && pass "S3 the new image was processed" || fail "S3 plate_3 missing"

fi

# ---------------------------------------------------------------------------
if only S4; then
say "S4: --mode measure as its own stage over the same out"
make_project "$WORK/s4" "stages:
  run:
    cmd: $CMD
    deps: [data]
    params:
      - pipeline.pht-pipe.json:
    outs:
      - out/deliverables: {persist: true}
      - out/results: {persist: true}
      - out/.phenotypic: {persist: true}
  remeasure:
    cmd: uv run python -m phenotypic --mode measure -o out -p pipeline.pht-pipe.json
    outs:
      - out/deliverables: {persist: true}"
"${DVC[@]}" repro > repro.log 2>&1; rc=$?
[ $rc -ne 0 ] && grep -qi 'overlap' repro.log && pass "S4 DVC refuses a second stage over the same outs" \
             || { fail "S4 expected an overlapping-outs error (rc=$rc)"; tail -20 repro.log; }

fi

say "done"
exit $FAILED
