# PR 288 run lifecycle review

Reviewed commit `392e76788e0f32f1a5411e58754230f88247a143` against `853bc5bf764858d49eb27dce100845290d616e9d`. Scope covered the SLURM observer, terminal waiter verdict, and durable GUI run registry.

## Findings

### P2. Preserve an unobserved local measure outcome across GUI restarts

The new measure exit handler uses the measure process's exit code. On startup, the registry still recovers every nonterminal local record from the forward output's state. A completed forward run can therefore make a measure pass appear `complete` after the GUI restarts without observing that pass's exit. The dead-owner release also uses the forward state and can persist the same false success. Rehydrate a local measure pass with no recorded exit as unknown. When releasing its dead owner, record a terminal disposition that retains the uncertainty about the outcome. [Local exit handling](https://github.com/exfab/PhenoTypic/blob/392e76788e0f32f1a5411e58754230f88247a143/src/phenotypic/_gui/shell/_runs_registry.py#L897-L911) · [Startup rehydration](https://github.com/exfab/PhenoTypic/blob/392e76788e0f32f1a5411e58754230f88247a143/src/phenotypic/_gui/shell/_runs_registry.py#L1275-L1308) · [Dead-owner release](https://github.com/exfab/PhenoTypic/blob/392e76788e0f32f1a5411e58754230f88247a143/src/phenotypic/_gui/shell/_runs_registry.py#L1819-L1835)

Reproduced on the PR head using `build_complete_run`, a persisted running measure record, and a child that exited `1` while the registry was disconnected. A fresh registry restored `status='complete'`, `cli_mode='measure'`, and `returncode=None`.

### P2. Report a failed SLURM submission after its jobs drain

When a chunk or continuation submission fails, the dispatcher records `terminal_status='failed'` and a `terminal_error` without setting `closed_by`. If a job is still draining, the observer records `cancelling`. The following poll sees that status and commits `cancelled` once all jobs end. That path bypasses PB5's new fence error handling. Give a matching terminal failure precedence over the inferred cancel once jobs drain. This also covers a poll between the dispatcher's fence deactivation and its error write. [Failure writer](https://github.com/exfab/PhenoTypic/blob/392e76788e0f32f1a5411e58754230f88247a143/src/phenotypic/_cli/_cli_slurm_lifecycle.py#L924-L952) · [Observer routing](https://github.com/exfab/PhenoTypic/blob/392e76788e0f32f1a5411e58754230f88247a143/src/phenotypic/_gui/run_console/_slurm_observer.py#L630-L705)

Reproduced with the PR's existing failed-fence fixture and two observer polls. The scheduler reported one job `COMPLETING`, then `CANCELLED`. The registry recorded `cancelling` followed by `cancelled` and discarded the fence error. The base also uses the cancellation state while these jobs drain. The PR adds an explicit requirement to surface this failure reason and a test that starts after the jobs have already ended. [Existing test](https://github.com/exfab/PhenoTypic/blob/392e76788e0f32f1a5411e58754230f88247a143/tests/unit/gui/run_console/test_slurm_observer.py#L2115-L2129)

### P3. Preserve valid owners when `cli_mode` has an unexpected JSON type

A JSON array or object reaches the new set membership check and raises `TypeError`. The loader then discards the whole owner, and the claim gate rejects every subsequent GUI launch on that output as an invalid generation owner. Check that the field is a string before testing membership so an unknown value uses the documented `full` fallback. [Owner reader](https://github.com/exfab/PhenoTypic/blob/392e76788e0f32f1a5411e58754230f88247a143/src/phenotypic/_gui/shell/_runs_registry.py#L1627-L1632) · [Claim gate](https://github.com/exfab/PhenoTypic/blob/392e76788e0f32f1a5411e58754230f88247a143/src/phenotypic/_gui/shell/_runs_registry.py#L1717-L1725)

Reproduced by changing only a valid persisted owner's `cli_mode` to `[]`. Launch allocation failed with `output has an invalid generation owner`.

## Verification

Ran isolated local reproductions using the actual PR registry and SLURM observer with the repository's run fixtures. Scheduler states were simulated. Diff whitespace check passed for all three reviewed runtime files.
