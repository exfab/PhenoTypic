# Run state: what is tracked, and how to read it

This page is the reference for **a run's machine state** — what PhenoTypic
writes down about the progress of a run, what it computes instead, and which
call answers each question.

Read it before adding any counter, flag, marker or cached count under
`.phenotypic/`. The organising principle of this subsystem is **move state that
is tracked to state that is checked**: a value that can be recomputed from
artifacts on disk must be recomputed, because a stored copy can disagree with
the thing it describes and nothing will fail to say so.

```{admonition} Keep this page current
:class: important

This page is the reference other documents point at, including
`src/phenotypic/_cli/CLAUDE.md`. **If you add, remove or change a tracked
state, a proof, or a consumer, update this page in the same change** — see
the **Changing the state model** section below for the checklist. A
reference that is updated later is a reference nobody can trust in between.
```

---

## Reading state: one call

```python
from phenotypic.sdk_ import resolve_run_state

state = resolve_run_state(output_dir, depth="deep")
state.completion            # "complete" | "incomplete" | "failed" | "active"
state.diagnostics.verified  # int
state.images["<work_id>"].verdict   # "verified" | "unverified" | "failed"
```

`resolve_run_state(output_dir, *, depth="deep")` is the single answer to *"is
this run done?"*. Everything below exists to serve it.

**It never raises.** Any unreadable, absent or foreign directory degrades toward
`incomplete` rather than erroring, so callers do not need a `try` block. It
accepts a directory this package has never written to.

### `RunState`

| Field | Type | Meaning |
|---|---|---|
| `completion` | `Literal["complete", "incomplete", "failed", "active"]` | The verdict |
| `identity` | `RunIdentity` | Run-level identity tokens and digests |
| `images` | `Mapping[str, ImageState]` | Per-image state, keyed by `work_id` |
| `advisories` | `tuple[str, ...]` | Human-readable notes; **never branch on these** |
| `diagnostics` | `RunDiagnostics` | `accepted` / `verified` / `failed` counts |
| `depth` | `Literal["shallow", "deep"]` | The depth **actually performed** |
| `verified_at` | `datetime \| None` | When verification ran |
| `finalization_digests` | `frozenset[str]` | `accepted_finalization_digests` of the run's config; configuration the resolver already read, not evidence |
| `process_only_layer` | `str \| None` | The config's `--mode process` layer, or `None`; configuration, like the row above |

The last two exist so `run_finished_with_failures(state, output_dir)` can judge
the caller's own state without a second read of `processing_state.json`, which
could describe a different instant.

`RunIdentity` carries `processing_generation`, `restart_epoch`,
`scheduler_epoch`, `owner_generation`, `inventory_digest`,
`scientific_config_digest`, `finalization_input_digest`.

`ImageState` carries `work_id`, `dataset`, `image_stem`, `stages`, `verdict`,
`reason`.

`stages` is an **open map** — `stage1` / `stage2` / `stage3` / `measured`
today, more later. Nothing enumerates its keys. Ask `"stage3" in
state.stages`, which is what makes a future stage additive rather than a schema
break.

### Verdict precedence

Total and ordered, first match wins:

```
complete  >  active  >  failed  >  incomplete
```

There is no `contradictory`. `complete` outranks `active` because a run proof
covers the *current* inventory. `active` outranks `failed` so a failure from a
previous attempt cannot mask an attempt currently retrying it.

### Choosing a depth

| | `deep` | `shallow` |
|---|---|---|
| What it does | Re-verifies every declared artifact's content | Re-stats recorded `(size, mtime_ns)` tuples |
| Cost | O(N) hashing | O(N) `stat()` |
| Use for | Publishing, finalizing, anything that writes | Listing runs, polling, GUI status |

`shallow` falls through to a deep pass for any image absent from the cache,
moved, minted under a different identity, or unreadable — so `RunState.depth`
reports what actually happened, and a cold `shallow` call returns `"deep"`.

```{admonition} INV-VERDICT
:class: warning

A cached entry can only ever license **skipping** a re-verification the caller
already performed. It can never produce a positive verdict on its own, and the
run-level proofs are re-verified on every call regardless of depth.
```

---

## (a) Tracked state — written down, and irreducibly so

**Four things are written down.** The last column is load-bearing: if a
proposed fifth entry cannot fill it, the value is derived and belongs in
section **\(c) Derived, and by what**.

| # | State | Path helper | Writer | Why it cannot be derived |
|---|---|---|---|---|
| 1 | Accepted inventory | `processing_state_path` → `config.work_ids` | `create_initial_state` (`_cli_state_management.py:206`), resume | A directory listing answers *what is here*; this answers *what this run accepted*. They differ the moment an input arrives mid-run. |
| 2 | Terminal failures | `terminal_failures_jsonl_path` | `append_terminal_failure` (`_cli_failure_tracker.py:344`) | **A failure leaves no artifact.** Absence of output is indistinguishable from not-yet-started. |
| 3 | Liveness & ownership | `slurm_lifecycle_path`, `gui_launch_owner_path`, the lifecycle ledger | CLI submitter / the GUI | Facts about external systems and live processes. A worker killed by the scheduler leaves no trace of having run. |
| 4 | `restart_epoch` | `restart_epoch_path` | `bump_restart_epoch` (`_cli_identity.py:386`) | A content-derived generation cannot distinguish *deliberately fresh attempt* from *same configuration again*. |

**Entry 2 is the one to read twice.** `completion == "failed"` has exactly one
source: an image verdict of `failed`, which comes only from this journal. Every
other fact about a run can be re-derived by looking at the tree; this cannot.

### Under entry 3: the measure-done marker (#282 U18)

A SLURM `--mode measure` pass writes down one more fact of entry 3's kind,
scoped to the pass:

| State | Path helper | Writer | Why it cannot be derived |
|---|---|---|---|
| Measure-done marker, one per image per pass | `measure_done_marker_path(output_dir, epoch, dataset, stem)` → `.phenotypic/progress/measure_done/<epoch>/<ds>/<stem>.json` (`DIR_MEASURE_DONE`) | `write_measure_done_marker` (`_cli/_cli_staged_resume.py`), called by `run_measure_step` after the measure core returns, under the epoch's commit guard | A same-pipeline measure core can leave the store root and table byte-identical, so the store cannot tell a finished step from one the scheduler killed before its table rewrite. As with entry 3, a killed worker leaves no trace of having run. |

An image with no marker under the pass's epoch is not measure-done:
`_republish_stage4_status` reads it `not_ready`, so the controller resubmits
it (U15), Stage 4 never takes it (and its worker refuses it,
`PENDING_NOT_MEASURED`), and the measure finalizer counts it unfinished (U16).
**`resolve_run_state` never reads it**: it is not a verdict input, only the
measure pass's own question of which images it finished. Every reader names
its own epoch, so an earlier pass's markers mean nothing; the next measure
submission deletes them (`clear_measure_done_markers`) before it publishes its
epoch, and `--restart` clears them with the rest of `progress/`. A local
measure writes none: one process sees its own measure loop.

### What survives `--restart`

`clear_machine_state` deletes everything under `.phenotypic/` except
`_PRESERVED_ON_RESTART`, which has exactly four members:

```python
frozenset({
    TERMINAL_FAILURES_JSONL,
    RESTART_EPOCH_JSON,
    DIR_LEGACY_V2,
    REFERENCE_METADATA_CSV,
})
```

`restart_epoch.json` is preserved because **a counter that resets on the
operation it fences is not a fence**. `legacy-v2/` is preserved because a
restart is not a revert. `reference_metadata.csv` is preserved because it is a
**run input**, not a verdict: the byte-exact snapshot of `--metadata` that a
`--mode process` run whose pipeline reads reference metadata (`SubtractBlank`)
falls back to when `--metadata` is not passed again — the process-mode twin of
`deliverables/metadata.csv`, which lives outside `.phenotypic/` and survives a
restart for that reason. Written by `snapshot_reference_metadata`
(`_cli/_cli_reference.py`); read through `resolve_reference_table_path`, by the
run preflight and by startup when it plans the reference manifest.

`reference_manifest.json` beside it is **not** preserved: it is derived (see
**\(c)**), and the next startup derives it again.

### Configuration recorded beside the inventory is not tracked state

The processing state's `config` block also records **configuration**: values
the run was started with, which say nothing about its progress. Three of them
record the run's initial CLI call, which names the per-image figure folders
(spec `2026-09-22-figures-in-ome-zarr` §1a):

| Key | Value |
|---|---|
| `figures_run_date` | the UTC date the run started, `YYYY-MM-DD`: every store's figure run folder is `figures/<figures_run_date>-<pipeline sha[:12]>/` |
| `initiated_at_utc` | the call's UTC timestamp, ISO-8601 with a trailing `Z` |
| `initiated_pid` | the call's process id |

`create_initial_state` writes them once, and a resume rewrites them unchanged.
`--restart` and `--overwrite` start a new call. Measure mode keeps no processing
state, so on SLURM its submitter writes the same three keys into
`job_metadata.json` instead. Workers in another process read them back with
`recorded_run_initiation` / `metadata_run_initiation`
(`_cli_state_management.py`), and never from a command line.

They are not a fifth tracked state: `resolve_run_state` never reads them, and
no verdict is derived from them. They are **excluded from the work-id
digest** (`processing_configuration_digest`) and from `processing_generation`:
a resume on a later day must not invalidate a single finished image.

---

## (b) Content proofs — evidence, not tracked state

Three digest manifests over artifacts that already exist. They record nothing
that is not recoverable by re-reading what they describe; what they add is
*that it was checked, and under which identity*.

| Proof | Path helper | Covers |
|---|---|---|
| Per-image record | `image_record_path(output_dir, dataset, stem)` | One image's artifacts and stages |
| Aggregate proof | `aggregate_publication_marker_path` | The aggregated outputs |
| Run proof | `run_completion_marker_path` | The run against its accepted inventory |

**Publication order, and it is never reordered:**

```
store root zarr.json  →  per-image record  →  aggregate proof  →  run proof
```

Each step certifies only what the previous one has already made durable, so an
interruption always leaves a tree that is **behind** rather than one that is
**wrong**.

### Why the aggregate proof refuses

`aggregate_proof_refusal(output_dir)` returns why the aggregate proof is not
current, or `None` if it is. It is deliberately separate from the predicate:
folding the reason into the return value would tempt a caller into branching on
*which* cause and treating some as recoverable. They are not.

```{note}
`aggregate_proof_refusal` is **not yet exported** from `phenotypic.sdk_`, and
its user-facing consumer is not wired — the message a user sees still comes
from `OutputRoot.discover`. This is the capability, not its wiring.
```

### Which submission published

The aggregate proof and the run proof both carry `execution_epoch`: the SLURM
generation of the finalizer that wrote them, or `"local"` (run proof) / `null`
(aggregate proof) for a local run. A finalizer that closes the lifecycle fence
also records `closed_by: "finalizer"` in it. A cancel (`cancel_generation`,
`deactivate_orchestration`) leaves `closed_by` unset, and so does
`retire_dead_lifecycle_fence`, which a forward run or recompile calls to close a
fence whose jobs have all ended before it publishes its own. `phenotypic-wait` reads
these to decide whether *this* submission published (#281 spec C3). Digests
cannot answer that: a `--mode measure` resubmission keeps no run state, so an
earlier run's proofs still match it after its own finalizer dies. Neither field
is a verdict input: `resolve_run_state` never reads them. An aggregate proof or
fence written before the fields existed reads as "not this submission".
A fence of the generation that carries a `terminal_status` is never "this
submission published", whichever proof names it: the `--mode measure`
finalizer writes `closed_by: "finalizer"` and `terminal_status` together when
its pass left images neither republished nor journalled (#282 U16), after it
has already stamped the aggregate proof.

---

## \(c) Derived, and by what

One row per fact, naming the function. This is the table that stops the next
contributor writing a counter.

| Fact | Derived from | By |
|---|---|---|
| *Is this run done?* | (a) 1–4 plus the proofs in (b) | `resolve_run_state(output_dir, depth=...)` |
| `processing_generation` | `sha256(pipeline_sha256 ‖ per_image_config_digest ‖ restart_epoch)` | `derive_processing_generation` (`_cli_identity.py:148`) |
| `work_id` | schema version, dataset, input-relative path, input sha256, pipeline fingerprint, per-image config digest, mode, and the per-image reference digest (when the pipeline reads reference metadata, outside `--mode measure`) | `work_id_for_image` (`_cli_failure_tracker.py:404`); the SLURM worker's `_worker_work_identity` reads the same digest through `image_reference_digest` |
| per-dataset completed / failed counts | the per-image records | `RunState.diagnostics` — **and nothing branches on these** |
| each image's reference plan and per-image reference digest (`.phenotypic/reference_manifest.json`) | the reference table (`--metadata`, else its snapshot), the input directories' listings, and the reference images' bytes (a store's root `zarr.json`) | `plan_references` (`_cli/_cli_reference.py`), published by `publish_reference_inputs` at every forward startup; read by the worker cores through `worker_reference_context` and by `work_id_for_image` / `_worker_work_identity` through `image_reference_digest` → `reference_digest_for` |
| the master | the record-authorized embedded tables, each projected onto its own descriptor's `measurement_columns`, minus any store the projection excludes — and nothing else | `finalize_run` → `project_embedded_measurement_table` |
| *how many verified images the published master does not carry* | the aggregate proof's `source_image_count` vs. the live verified count | `resolve_run_state` → `RunState.advisories` (count clause) |
| *which store a re-finalization will exclude again* | each verified image's record (does it declare a `measurements` artifact?) and its store root (does it declare a projectable `measurement_columns`?) | `resolve_run_state` → `RunState.advisories` (naming clause) |
| *does this image wait for Stage 4?* (Stage-4 pending, #282) | `stages.stage3` in the per-image record file, a store bound to the image's work id, a measurement table in its journal run, and no valid record | `stage4_status` → `stages_1_to_3_done` (`_cli/_cli_staged_resume.py`); `"done"` is `valid_image_success`, the same record check as every other image |
| the run's terminal stage: which stage's `completed` event is an image's overall completion | the recorded `embed_stage` config value (`"gpu"` → `"stage4"`, anything else or absent → `"stage3"`) | `run_terminal_stage` (`_cli/_stages.py`), passed as `aggregate_state_from_events(..., terminal_stage=)` by every caller |

**Stage-4 pending is derived, not a new tracked state.** A run that embeds on
the GPU writes nothing that says "waiting for Stage 4": Stage 3 records
`stages.stage3` and writes no record, and the absence of a valid record is the
rest of the answer. `resolve_run_state` therefore reads such an image as not
yet verified, which is what it is, and needs no Stage-4 branch. The recorded
`embed_stage` is configuration (see **Configuration recorded beside the
inventory**), outside the work-id digest.

**The reference manifest is written down only so other processes read one
derivation.** Stage-3 and SLURM workers know the run root and a dataset name,
not the input tree, so startup plans every image once and publishes the result;
it is never a source of truth. It is rewritten at every forward startup
(`_prepare_incremental_startup`, before that invocation's first work-id),
removed when the operations the mode runs read no reference metadata, cleared
by `--restart` (the next
startup derives it again), and never touched by `--mode measure`. A worker
refuses it when the table's bytes no longer match its recorded SHA-256, or when
the image's digest no longer matches the one its work-id was computed from (a
later invocation re-planned it). In either case it refuses rather than apply a
plan made against a different table, and the refusal is not a terminal failure,
so the next run re-attempts the image. An image whose planning failed is
recorded as `unplanned:<reason>`, so fixing one cause and hitting another gives
it a new work-id.

**An excluded store makes a fully verified run read `incomplete`.** The
projection (P7 Task 4) leaves out a store whose table it cannot project safely —
no measurement descriptor, or same-label rows that disagree — and the aggregate
proof certifies only the stores the master actually carries. `resolve_run_state`
then finds a verified set larger than the proof's, and reports `incomplete`.

**`resolve_run_state` says so, in two advisories, and neither is tracked state.**
The verdict is unchanged — the run *is* incomplete — but the reason is now
readable off the tree instead of surviving only as a `logger.warning` that is
gone by the time anyone looks, and re-running finalization reaches the same
verdict *and* re-derives the same advisory.

- **The count clause** reads `source_image_count` from the aggregate proof and
  compares it against the live verified count. It is the **backstop**: it fires
  for all four of the projection's exclusions, including the two the naming
  clause cannot see. It also fires for the wholly benign case of an image
  verified after the master was published, which a rolling input reaches on its
  own between finalizations — so it **reports the gap and refuses to diagnose
  it**, naming both causes and the fact that re-running finalization resolves
  one and reaches the other again. Do not reword it into an exclusion alert.
  The benign case is the common one, and this page's own argument for gating
  the schema advisory is that an advisory which is always on teaches people to
  ignore the one that matters.
- **The naming clause** names each verified image whose *record* authorizes a
  `measurements` artifact while its *store root* declares no projectable
  `measurement_columns`. That conjunction is the inconsistency: a record
  promising the finalizer a table the store does not declare. This is the
  clause that accuses, and it only accuses where the store itself is
  demonstrably inconsistent.

```{admonition} The naming clause is a SUBSET — two of the four causes
:class: important

`project_embedded_measurement_table` excludes a store for four reasons. The
naming clause covers the two that are visible in the store's root document: no
`measurements` descriptor for the run folder the record certifies
(`tables.runs.<n>-<sha12>.measurements`, or `tables.measurements` in a v1
flat store), and a descriptor whose `measurement_columns` is not a list of
strings.

The other two are properties of the Parquet payload — a metadata-joined table
that repeats rows while declaring no `target.column`, and one whose same-label
rows disagree across the projected columns — and **they are not named, by
design**. Answering them means opening a per-image Parquet from a reader the
GUI polls every few seconds, which would make reading a run's state cost what
finalizing it costs. On those two, the count clause is the only signal in the
run state and the finalization log names the store.

So: a shortfall with no store named does **not** mean nothing was excluded. It
means nothing was excluded *for a reason this reader can see*.
```

Both clauses are **depth-invariant**. The naming clause's two facts are
recorded into each image's `measured` stage during verification, out of the
same single read of the store root the metadata-snapshot advisory already pays
for, so they ride the verification cache and a warm `shallow` pass emits them
without opening a store. The count clause reads one small sidecar, O(1) in
images.

Because those facts ride the cache, **`VERIFICATION_CACHE_VERSION` went 1 → 2
in the same change**. A version-1 entry has valid stat tuples and neither fact,
so a warm shallow pass would have reused it and emitted no advisory — a
diagnostic silently switched off by a cache. That constant's comment already
required a bump when the *rules* of deep verification change rather than the
JSON shape; this is the first bump to invoke it.

```{admonition} The proof records the digest, not the set
:class: note

`source_set_digest` is `canonical_digest(sorted(work_ids))` and
`source_image_count` its arity. **The list is not recoverable from the proof**,
so "which images did the master leave out?" cannot be read back out of it and
has to be re-derived from the tree — which is what the naming clause does, and
why it answers for two of the four causes rather than all of them. Do not
"fix" this by writing the list into the proof: that is a fifth tracked state
wearing a proof's clothes, and the derivation above already answers the
question the operator is asking.
```

`processing_generation` folds **only configuration values** — a pipeline hash, a
per-image config digest, and a restart epoch. No paths, no timestamps, no
measurements. Two runs of the same configuration on different nodes mint
identical digests, which is why tests compare it **exactly**. Tolerance belongs
to measurement outputs, never to configuration identity.

**Deleted, and must not come back:**
`processing_state.datasets.{completed,failed,started}` as live state;
`manifest.json` as evidence; the event log as a completion source.

### Stage-4 work in progress (#282)

A run that embeds on the GPU adds resume work and controller bookkeeping under
`.phenotypic/`. **None of it is tracked state**: `resolve_run_state` reads none
of it, and no verdict comes from it: a lost signal costs re-embedding that
key, never a wrong verdict. It is listed here because it is written and branched on,
like the Stage-2 signal it mirrors.

| Artifact | Path helper | Writer | Read by, and for what | Deleted |
|---|---|---|---|---|
| Stage-4 signal, one per image per embedder key | `stage4_signal_path(output_dir, dataset, key, stem)` → `.phenotypic/progress/stage4_payload/<ds>/<model>/<layer>/<region>/<stem>.parquet` (`DIR_STAGE4_PAYLOAD`) | `write_stage4_signal` (`_cli/_cli_stage4_signal.py`), atomic, from `run_stage4` as each key drains; its Parquet footer fences it with `work_id`, `run_id`, `root_sha256` and `key` | `classify_stage4_signals`: a key's signal is reused only at the **live** store root, so a round killed after one backbone commits without re-embedding; `stage4_signal_mtimes`, one `stat` per key, for the controller's progress digest | `delete_stage4_signals` after the image's record (the consume); every stale key at classification; a published image's leftovers by `sweep_orphan_stage4_signals` (locally before Stage 4, and by the controller before each classification; `sweep_republished_stage4_signals` in a measure pass); a core re-run (`drop_stages_1_to_3_done`) and a Stage-1 re-run (`clear_downstream_artifacts_for_stage1`); a per-image Stage-4 failure; `--restart` with `progress/` |
| Stage-4 round worklist | `stage4_worklist_path(output_dir)` → `.phenotypic/slurm_scripts/stage4_worklist.json` | `write_stage4_worklist` (`_cli/_cli_staged_orchestration.py`), atomic, by the controller once per round: the retryable set only, sorted, split over the shards | `load_stage4_worklist`: each Stage-4 shard's slice by array index; the controller keeps it when the round's token is already ledgered | Rewritten by the next round; cleared with `slurm_scripts/` by `--restart` |
| Stage-4 round counters | `orchestration_state_path(output_dir)` → `.phenotypic/staged_orchestration.json`: `stage4_round`, `stage4_last_progress_digest`, `stage4_zero_progress_rounds` | `initialize_orchestration` (zeros) and `_submit_stage4_round` (`_cli/_cli_staged_controller.py`) | The controller's zero-progress rule: two unchanged rounds submit the finalizer and record nothing for the leftovers (U7); `recorded_stall_lines`, for the finalizer's log | With the orchestration state, by the next submission |
| Stage-1/3 retry counters | the same file: `<stage>_retry_round`, `<stage>_retry_chunk`, `<stage>_last_retryable_digest`, `<stage>_zero_progress_rounds` for `stage1` and `stage3` | `_resubmit_dead_tasks` and `_start_retry_round` | The same rule for tasks that died without a result (U15); read with defaults, so a state written before #282 drives as before | As above |

The counters are entry 3's kind of fact, about scheduler jobs, and Stage 4's are
separate from Stage 2's (`round`, `last_retryable_digest`,
`zero_progress_rounds`) so a GPU embedding round never inherits a detection
stall. The measure-done marker (#282 U18) is the one Stage-4-era file that is
documented under (a) instead: a killed measure step leaves no other trace.

---

## (d) Retained, and read by nothing

Two directories survive on disk without belonging to any table above, and both
need saying **because** they look like counter-examples to (a)'s "four".

| Artifact | Written by | Consulted by | When it may be deleted |
|---|---|---|---|
| `.phenotypic/legacy-v2/` | `--mode migrate`, moving `image_complete/` and `stage3_complete/` aside | **Nothing.** It exists only so `migrate --revert` is a rename back. | Once the tree has been reprocessed, or the operator accepts migration is final. |
| `.phenotypic/verification_cache.json` | `persist_states` after a deep pass | Only `resolve_run_state(depth="shallow")`, and only to **skip re-hashing** an unchanged artifact | Any time. A missing cache costs one deep pass. |

**The test for whether a future artifact belongs here or is a fifth tracked
state: nothing branches on it, and no verdict is derived from it.** Delete
either of these and every answer the system gives is identical — only slower
(the cache) or one option poorer (the revert).

---

## The one that fits none of the above: `migration_manifest.json`

`.phenotypic/migration_manifest.json` is written by `--mode migrate`, is
**never unlinked** by anything in `src/`, and **is branched on** — so it fails
(d)'s test — yet it is not one of the four in (a).

It is worth understanding rather than tidying away. It arrived as migrate's
*work manifest* (tasks, offsets, merkle proofs), and its **existence** was then
re-purposed as the answer to *"was this tree migrated?"*, which gates the
continuation refusal in `_output_was_migrated` (`phenotypicCLI.py:714`).

That call is keyed on the manifest deliberately, and the docstring records why
the two more obvious signals are both wrong:

- **`PROVENANCE_MIGRATED` on the per-image records says `forward` on exactly
  these trees.** See **Provenance has two writers** below.
  Anyone reaching for provenance here will find it, and find it wrong.
- **`work_ids` keyed by bare stem is the *symptom*** of the admitted-set
  pollution the refusal exists to explain, so keying on it would be circular
  and would break the moment that defect is repaired.

It is self-limiting in the right direction: `clear_machine_state` deletes it
along with the rest of `.phenotypic/`, so the `--restart` the refusal
recommends ends the tree's migrated status rather than leaving a permanent
special case.

```{admonition} Known defect
:class: caution

This path is **hand-joined** in two places (`phenotypicCLI.py:747`,
`_cli_migrate.py:1767`) rather than resolved through an `sdk_` helper, against
this repository's own rule. If you touch either site, add a path helper in
`sdk_/_io_constants.py` and route both through it.
```

---

## Provenance has two writers

`record_rejection` (`sdk_/_image_record.py:207`) skips the `work_id` comparison
for `PROVENANCE_MIGRATED` records, because a migrated tree's identity cannot be
re-derived and is marked unavailable rather than fabricated. **Absent means
`"forward"`**, so a writer that forgets the field produces a fenced record
rather than an accepted one.

**But not every record written during a migration carries `"migrated"`**, and
the difference is the code path, not the mode:

| Path | Publisher | Provenance written |
|---|---|---|
| Converting an existing marker into a record | `_cli_migrate_state.py:350` | `migrated` |
| Minting a record from outputs (MIG-11) | `_cli_migrate_state.py:1080` via `publish_image_record` | `migrated` |
| Migrating the image artifact itself | `_cli_migrate_image.py` (`migrate_image_task`) via `publish_image_success` | the existing record's, when it carries an identity for this image (`_existing_marker_identity`); otherwise **`forward`** |
| Republishing after a table rewrite (migrate's `tables_v2` step, `--mode measure`) | `_cli_recompile_tables._republish_table_marker` via `publish_image_success` | the record's own, kept verbatim |

`publish_image_success` takes a `provenance` parameter that defaults to
`PROVENANCE_FORWARD`. Only the two paths that keep an existing record's
identity pass anything else (#281 P3 review I1, I2): a republish that kept a
migrated `work_id` but wrote `forward` would fence the record on an identity it
was never minted for. A record migrate builds from the legacy marker or from
defaults is still `forward`, which is why `_cli_migrate_state.py`'s mint path
calls `publish_image_record` directly.

**Do not use record provenance to ask whether a tree was migrated.** Use the
migration manifest.

---

## Known consumers

Every site that reads run state, what it reads, and what it decides. Add a row
here when you add a consumer.

| Consumer | Reads | Depth | Decides |
|---|---|---|---|
| `phenotypicCLI.py:2590` | `diagnostics.verified`, `diagnostics.accepted` | `deep` | Whether startup must refresh publication |
| `phenotypicCLI.py:3063` | `diagnostics.verified` | `deep` | Whether to finalize measurements |
| `phenotypicCLI.py` (`_unpublished_images`) | each image's `verdict` | `deep` | Under `--embed-stage gpu`, which images a local run has not published: its staged-complete mark and exit code (`1`, or `3` when every one failed terminally). Stage 3 writes `stages.stage3` and no record there, so a Stage-3 marker is not completion (#282) |
| `phenotypicCLI.py:714` (`_output_was_migrated`) | `migration_manifest.json` | — | Whether to refuse continuation and name `--restart` |
| `_cli/_cli_checkpoint_handler.py:310` | `diagnostics.verified` | `deep` | Raise vs. close a terminal-incomplete lifecycle |
| `_cli/_cli_completion.py` | the three proofs | — | Publishes them; the writer side |
| `_gui/shell/_runs_registry.py` (`_rehydrated_status`) | `.completion`; `run_finished_with_failures(state, output_dir)` over the same state | `shallow` | Status of a historical output with no GUI launch generation, and of a released dead owner: `complete_with_failures` with its N when the verdict confirms a `failed` run |
| `_gui/shell/_runs_registry.py` (`_foreign_run_conflict`) | `.completion`, `.images` verdicts; `run_finished_with_failures(state, output_dir)`; `measurement_deliverable_exists(output_dir)` (the same existence check the verdict's no-proof arm uses); `.diagnostics` for the message only | `shallow` | The claim gate: a `complete` or a confirmed `failed` run is claimable; an unconfirmed `failed` run refuses, with its own remedy when every image failed beside an earlier generation's master. An `active` run is claimable for a forward launch (Run, Validate, SLURM) only when the CLI's own evidence says its fence is dead: `fence_is_retirable` (a retirable fence, a ledger row for its generation, and `live_slurm_job_ids` empty; a restored fence, #282); the GUI never retires it, the CLI does. Under such a dead fence the tree beneath is not consulted, so an `incomplete` or unconfirmed `failed` run is claimable and the relaunch continues it, as the CLI's "re-run the same command" does (user decision, 2026-12-03) |
| `_gui/shell/_runs_registry.py` (`observe_local_exit` and `observe_finished_without_submission`, via `_confirmed_failed_images`) | `run_finished_with_failures(state, output_dir)` | `shallow` | Whether a local exit `3`, or a SLURM submitter's in-process exit `3` that queued nothing (#283 PA1), is `complete_with_failures` (with N) or stays `failed` |
| `_gui/results_viewer/_output_root.py` (`OutputRoot.discover`; `OutputRoot.run_failed_images`) | full `RunState`; `run_finished_with_failures(state, output_dir)` over the same state, for a `failed` run only (via `_mutation_guard.mutation_failed_images`) | `deep` | Binds run state at discovery and gates opening via `core_readable`. Records the bound N, which `OutputRoot.run_permits_mutation` and `mutation_snapshot_is_safe` read: a `complete` run or a confirmed `failed` run is writable (#283 PA10, D2) |
| `_gui/results_viewer/_mutation_guard.py` (`run_permits_mutation`; `OutputMutationGuard.authorize`) | `.completion`; `run_finished_with_failures(state, output_dir)` over the guard's **fresh** and **verified** deep states; `.identity.digest()` beside it | `deep` | Whether a curation, QC or Analysis write is authorized: at bind, on the fresh state and on the verified state, a bundle, a `complete` run or a confirmed `failed` run passes. The receipt records N (`failed_images`); a fresh N unlike the bound one, or a verified N unlike the fresh one, refuses (#283 PA10, spec §9 call 14). `output_mutations_disabled` and `output_read_only_diagnostic` ask the bound form |
| `_gui/results_viewer/_processing_inventory.py:106` (`load_or_scan_processing_inventory`) | `run_permits_mutation(run_state, output_dir)` over the state discovery bound | `deep` | Whether the processing inventory is reusable and `exhaustive` (a confirmed `failed` run is terminal, so it is) or `read_only_bounded` |
| `_gui/_snapshot_status.py` (`_run_state`, `_confirmed_failed_images`) | `.completion`; `run_finished_with_failures(state, output_dir)` over the same state, for a `failed` run only | `shallow` | Live status for a bound snapshot: a confirmed `failed` run reads "Run complete · N images failed" while the snapshot is current and "Changed on disk" once it is not (#283 D3, I4) |
| `_gui/run_console/_launch_plan.py` (`launch_plan`, through `sdk_.recorded_embed_stage`) | `processing_state.json`'s `config` block, `embed_stage` (`EMBED_STAGE_CONFIG_KEY`): a plain read (`_read_state_config`), never `load_processing_state`, cached on the state file's stat | — | Whether a full-mode launch continues a run, and the stage it recorded: the U12 adoption and R3 in the run console's launch plan (#283 PB2). No readable state means no continuation |
| `_gui/run_console/_slurm_observer.py` (`_run_marker_observation`) | `.completion` | `shallow` | While jobs drain (the fence still active, or a ledgered job not yet ended): whether a SLURM run is `reconciling`, or `complete` after the publication grace. A marker that reports failure is terminal `failed` at any time. Once the fence is inactive and every ledgered job has ended it decides nothing: `finished_run_outcome` decides every run (#282 PB5, blocker 2) |
| `_gui/run_console/_slurm_observer.py` (`_finished_without_marker_observation`; the readers rule's one `_cli` exception) | `_cli_wait.finished_run_outcome(output_dir, generation)`: the waiter's code and `run_finished_with_failures`' N from **one shallow `resolve_run_state`, inside `_cli_wait._run_snapshot`**, once per terminal transition. The observer makes no direct call (the AST guard `test_the_observer_asks_resolve_run_state_once_and_shallowly` counts only direct calls), but it does cause this one | `shallow` | Once the fence is inactive and every ledgered job has ended, **every** SLURM run, staged or not, published or not: `complete_with_failures` with N, `complete`, or `failed` (#283 PA1 T5; #282 PB5, blocker 2). Only the `cancelling` arm and explicit `failed` evidence (a terminal marker or a staged state that reports failure) take precedence; staged and marker evidence drive `reconciling` while jobs drain. `FinishedRunOutcome` also carries `generation_failures` (a measure pass's own journalled failures, its N when positive), `cancelled` and the fence's `terminal_error`, which is the detail whenever the fence carries one (#282 U16), all from the same snapshot and one fence read. N is `None` when the code is `3` without a run-level count (a measure resubmission's rule 2, a process run's rule 4), and every surface then reads "some images failed" (review-pa1 I-3). A cancelled run reads `failed` even when every image failed; a GUI restart reads it `complete_with_failures` (R2-M4, accepted) |
| `_cli/_cli_wait.py` (`_completion`, `_published`; `phenotypic-wait`) | `.completion`; the fence's `closed_by` and `terminal_status`, both proofs' `execution_epoch` | `shallow` | Whether a SLURM submission has ended, and which exit code it ends with. A fence of the generation carrying a `terminal_status` is never published, whatever the proofs say: the measure finalizer closes so when its pass left images neither republished nor journalled, whose forward records still verify (#282 U16) |
| `_cli/_cli_wait.py` (`_run_snapshot`; `phenotypic-wait`, `finished_run_outcome`) | `run_finished_with_failures(state, output_dir)` and `excluded_store_names(state.images)` over the poll's one state; the aggregate marker's `execution_epoch` (`_proof_published_by`) | `shallow` | Whether a `failed` run exits `3` (the publication still covers it, or every image failed and nothing was published) or `5`, and which exit-5 line names the stores a finalize excluded. A fence of the generation carrying a `terminal_error` (#282 U16) takes its own line first, since that measure finalizer stamped the proof before it closed the fence failed |
| `_cli/_cli_staged_controller.py` (`unfinished_measure_entries`, `_dead_measure_indices`, `_classify_stage4`) | the measure-done marker; each record's `artifacts` and `lifecycle_epoch`; the terminal journal under the epoch | — | Which images a SLURM measure pass resubmits (U15), hands to Stage 4, and leaves unfinished, which closes the pass failed (U16) |
| `_cli/_cli_staged_controller.py` (`_classify_stage4`, `_stage4_progress_digest`, `_dead_stage1_indices`, `_dead_stage3_indices`) | `stage4_status` (each record, `stages.stage3`, the store's work id); the terminal journal under the epoch; the reference digest; the Stage-4 signals' `st_mtime_ns` | — | Which images a forward SLURM Stage-4 round embeds, which are terminal, and whether a round or a Stage-1/3 retry round made progress (U7, U15) (#282) |
| `_cli/_cli_stage4_worker.py` (`split_stage4_pending`, `_classify_image`) | `stage4_status`; the Stage-4 signals against the live store root | — | Which images a local Stage 4 takes, and per image whether to commit only, publish only or embed (#282) |

### Consumers that deliberately ask something else

Two sites look like they should call `resolve_run_state(...).completion` and
must not. Both carry a comment saying so; **do not "simplify" them**.

| Site | Asks instead | Why |
|---|---|---|
| `_gui/shell/_runs_registry.py` (`_local_completion_evidence_conflict`) | `_all_accepted_images_succeeded` | Asks *"have the accepted images succeeded?"*. `.completion` already requires the run proof, which would make the branch below it dead code. |
| `_cli/_dashboard/_manifest_builder.py:729` | `valid_aggregate_snapshot` | Runs during recompile, **before any run proof exists**. `.completion` asks whether a valid run proof covers the inventory, which is a different question. |

### `core_readable` is not `completion`

`core_readable(layout)` (`_gui/results_viewer/_output_root.py:140`) decides
whether the results viewer can open a bundle. It is **not** derivable from
`completion`: a curated-but-incomplete run is core-readable, and a completion
test that lists the acceptable verdicts gets it wrong. Ask `core_readable`
directly rather than approximating it.

### Status vocabulary is hand-copied

`_runs_registry._RUN_STATUSES` is the vocabulary; other GUI sites hand-copy it.
One copy (`_gui/results_viewer/_qc_tab/_rebuild.py:157`) silently fell a member
behind when `incomplete` was added, and an unrecognised status there does not
degrade — it **blocks a QC rebuild on a perfectly valid status**.

`test_every_status_vocabulary_in_the_gui_agrees_with_the_registry` walks the
package AST and is what catches this. **Do not add a member to the registry
without running it.**

---

## Where readers and writers live

```{admonition} INV-LAYER
:class: warning

`phenotypic.sdk_` may **never** import `phenotypic._cli`.
```

- **Readers live in `sdk_`.** `resolve_run_state`, the state types, the path
  helpers, `record_rejection`.
- **Writers stay in `_cli`.** `publish_image_record`, `publish_image_success`,
  `append_terminal_failure`, `bump_restart_epoch`, the migrate planners.

A GUI or notebook consumer imports from `phenotypic.sdk_` only. If you find
yourself wanting `_cli` from `sdk_`, the reader half belongs in `sdk_` and the
writer half does not move.

**Always resolve paths through the `sdk_` helpers.** Never hand-join names —
the one place that does is the known defect noted above.

---

## Changing the state model

A fifth tracked value appearing is a design regression, and the burden of proof
is on the addition. Before adding one:

1. **Try to derive it.** Can it be recomputed from artifacts plus (a) 1–4? If
   yes, it belongs in section **\(c)** as a function, not on disk.
2. **Fill in the last column of (a).** State why it cannot be derived. If you
   cannot, it is derived.
3. **Apply (d)'s test.** If nothing branches on it and no verdict comes from
   it, it is a retained artifact, not tracked state — document it in (d).
4. **Decide its `--restart` fate.** Add it to `_PRESERVED_ON_RESTART` only if a
   restart must not clear it, and say why in that set's docstring.
5. **Name its reader.** Tracked state with no reader is a leak; tracked state
   read from more than one place needs an `sdk_` accessor, not a second
   hand-join.

Then, **in the same change**:

- Add a row to the relevant table on this page — (a), (b), \(c) or (d).
- Add a row to the **Known consumers** table for every site that reads it.
- If it changes the status vocabulary, run
  `test_every_status_vocabulary_in_the_gui_agrees_with_the_registry`.
- If it adds a path, add an `sdk_/_io_constants.py` helper and use it
  everywhere.

Removing or renaming a state is the same checklist run backwards, plus deleting
its consumer rows. **A row that describes something no longer true is worse
than a missing row**, because it carries the authority of documentation while
being wrong.
