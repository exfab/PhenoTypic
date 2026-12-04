# Measure review gate

Tasks 1 through 3 pass this review gate. All three initial findings were reproduced on the first implementation and rechecked after the fixes in the working tree based on PR head `392e76788e0f32f1a5411e58754230f88247a143`. The recheck used temporary local outputs, the real registry and CLI, and simulated scheduler responses.

## Scheduler ownership

Originally, a Measure claim over a completed foreign output succeeded while a dispatcher-closed scheduler generation still had a live array job. In the recheck, the registry queried the generation's ledgered job. It refused the claim for both a live job and an unavailable scheduler, and admitted the claim once the scheduler confirmed the job had ended. The implementation also rechecks the fence and ledger after reading the forward verdict. The regression cases cover dispatcher, cancellation, and finalizer closures, a ledger change during the query, and multiple jobs recovered for one token. [Claim guard](../../../../src/phenotypic/_cli/_cli_staged_orchestration.py#L1231) · [Closed-generation tests](../../../../tests/unit/gui/shell/test_runs_registry.py#L651)

## Required Measure publication

Originally, a failed write to an existing Parquet mirror left old curation data in place while local Measure exited 0 and published a proof. For the recheck, I marked the old mirror's contents, made its individual writer raise an error, and ran the two-image local CLI pass. Both the TSV and Parquet cases exited 1. Each named its failed mirror in the final error line, omitted the success footer, and preserved the previous proof's bytes and modification time. [Required mirror writes](../../../../src/phenotypic/_cli/_cli_output_manager.py#L1016) · [Publication regression](../../../../tests/unit/cli/test_measure_pass_completion.py#L194)

## Detached local owner

Originally, a refused replacement left Recent Runs showing a dead PID after the owner file had been repaired. I repeated the transition from a rehydrated live owner to an exited owner, with one forward image record removed. Measure refused the incomplete output. The durable owner and the matching in-memory record both reported `failed` with the PID cleared. The registry revision advanced, and a fresh Recent Runs scan showed the repaired status. The update checks the generation before replacing the cached record. [Repair publication](../../../../src/phenotypic/_gui/shell/_runs_registry.py#L1876) · [Matching and replacement owner tests](../../../../tests/unit/gui/shell/test_runs_registry.py#L2300)

## Other claim controls

The initial review separately exercised a legacy unfenced ledger with one submitted job. The registry refused both a live job and an unavailable scheduler and accepted a confirmed terminal job. The active-fence tests cover a replacement generation and a new intent during the scheduler query. The owner reader checks the stored mode's type before consulting its allowed values. [Active-fence cases](../../../../tests/unit/gui/shell/test_runs_registry.py#L592) · [Owner reader](../../../../src/phenotypic/_gui/shell/_runs_registry.py#L1633)
