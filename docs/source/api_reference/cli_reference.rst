CLI Reference
=============

PhenoTypic provides a command-line interface for batch processing plate images.

For a guided walkthrough of the execution modes and the parameters worth
knowing, see the :doc:`CLI Execution Modes tutorial </tutorials/pages/cli_modes>`.

Usage
-----

.. code-block:: bash

   python -m phenotypic --mode full --pipeline PIPELINE_JSON --input INPUT_DIR --output OUTPUT_DIR [OPTIONS]

Path Options
------------

``-p, --pipeline PIPELINE_JSON``
   Path to a pipeline configuration file created with ``pipeline.to_json()``;
   legacy ``.json`` files are accepted. Required for ``full``, ``measure``, and
   ``process`` modes. Rejected in ``recompile`` and ``migrate`` modes, which
   reload the saved pipeline from the output root.

``-i, --input INPUT_DIR``
   Input image file or directory of plate images to process. Required for
   ``full`` and ``process`` modes. Rejected in ``measure``, ``recompile`` and
   ``migrate`` modes, which discover prior outputs from the output root. In
   ``--mode process`` a tree of OME-Zarr stores is valid input, and an
   ``--output`` equal to ``--input`` adds a run folder to each input store in
   place (see :doc:`Store Results in OME-Zarr </how_to/pages/zarr_storage>`);
   any other overlap of the two roots is refused.

``--image-manifest MANIFEST``
   Process exactly this subset of ``--input``: a UTF-8 text file with one image
   path per line, absolute or relative to ``--input``. Blank lines and lines
   starting with ``#`` are ignored. Accepted only with ``--mode full`` and
   ``--mode process``, and requires ``--input``. Refused with a usage error
   when combined with ``--sample`` or when the file lists no image (an empty
   manifest is never read as "all images"). An entry that names no scanned
   image, more than one, or the same image twice stops the run with an error
   (exit ``1``). The manifest's content digest is recorded, so a continuation
   must be given the same manifest, and ``--restart`` with a different
   manifest is refused while the output still holds an earlier subset's
   results.

``-o, --output OUTPUT_DIR``
   Directory where results (measurements, overlays under ``deliverables/overlays/<dataset>/``, checkpoints) are saved.
   Required for every mode.

Image Options
-------------

``--image-type {Image,GridImage}``
   Image class to use for loading. Case-insensitive. Default: ``GridImage``.

``--nrows N``
   Number of grid rows (GridImage only). When omitted, the pipeline preset is
   used, falling back to 8. ``--mode full`` refuses a value unlike a pipeline
   that presets both ``nrows`` and ``ncols``, because ``measure()`` lays out
   the preset grid and the two grids would disagree on every colony.

``--ncols N``
   Number of grid columns (GridImage only). When omitted, the pipeline preset
   is used, falling back to 12. Refused in ``--mode full`` when unlike a
   pipeline that presets both, as for ``--nrows``.

``--bit-depth {8,16}``
   Bit depth of the input images. Default: auto-detect. Pass it for integer
   inputs that are not ``uint8``/``uint16`` (for example ``int32`` TIFFs):
   otherwise each image takes the narrowest width its own values fit, so a
   dark frame and a bright one can land on different scales.

``--detect-mode MODE``
   Detection matrix source channel. One of ``gray``, ``red``, ``green``,
   ``blue``, ``MinRGB``, ``HsvS``, ``HsvV``, ``InvS``, ``LabL``, ``LabA``,
   ``LabB``. Default: ``gray``.

``--ext EXT``
   Deprecated for per-image output. Forward runs write a single OME-Zarr store
   per image; only overlay PNG rendering still consults this value. Default:
   ``tiff``.

Execution Options
-----------------

``-m, --mode {full,measure,recompile,process,migrate}``
   Select the execution mode. Default: ``full``.

   ``full``
      Apply the pipeline, measure, and emit all deliverables.

   ``measure``
      Re-run measurements from the per-image OME-Zarr stores in an existing
      output root. Requires
      ``--pipeline`` and ``--output``. Rejects ``--input``, ``--dry-run``,
      ``--restart``, ``--retry-failures``, ``--overwrite``, and
      ``--sample``.

   ``recompile``
      Rebuild aggregate deliverables from an existing output root. Requires
      ``--output``. Rejects ``--pipeline``, ``--input``, and ``--dry-run``.

   ``migrate``
      Explicitly upgrade one of three targets named by ``--output``. A **full
      legacy run** is converted **in place**, in two passes: metadata headers
      in every non-image target first, then each per-image
      ``results/<ds>/hdf/<stem>.h5`` to ``results/<ds>/zarr/<stem>.ome.zarr``
      with its completion marker recertified. A **direct OME-Zarr store** or a
      **process-output tree** has only its schema-v1 root provenance upgraded.
      Requires ``--output``; rejects ``--input`` and ``--pipeline``. Runs
      locally, or as a generation-scoped SLURM attempt with ``--slurm``;
      re-running it resumes interrupted work. Sources are kept unless
      ``--delete-sources`` is passed. Every other writing mode refuses an
      unconverted tree and points here. See
      :doc:`Migrate legacy results and provenance </how_to/pages/migrate_ome_zarr>`.

   ``process``
      Apply the pipeline and export one image layer per input, mirroring the
      input tree. Requires ``--pipeline``, ``--input``, ``--output``, and
      ``--layer``. Skips measurement, deliverables, QC and the dashboard; the
      one exception is an embedder that needs no objects (a grid embedder),
      whose table goes into each output store. Warns that ``--no-qc`` and
      ``--no-dataset-column`` are ignored, and that ``--metadata`` is ignored
      unless the pipeline reads reference metadata. Machine state lives under
      ``<output>/.phenotypic/``.

``--layer {rgb,gray,detect_mat,objmap}``
   Image layer exported by ``--mode process``; required there and rejected in
   other modes. The output format follows ``--process-format``:

   - ``rgb``, ``gray``: by default a single-series OME-Zarr store,
     ``<stem>.ome.zarr``, holding only that layer plus the pipeline that
     produced it (``attributes.phenotypic.provenance``) and the pipeline's
     per-image figures. The store carries no ``image_class``, so
     ``Image.load_zarr`` refuses it and ``Image.imread`` reads it as plain
     pixels; it is also valid ``--input`` for a later run. With
     ``--process-format tiff``, ``rgb`` is an integer TIFF at the source bit
     depth and ``gray`` a float TIFF.
   - ``detect_mat``: a float TIFF, full precision preserved.
   - ``objmap``: a 16-bit raw-label PNG, ``<stem>.png``. It is the object map
     the pipeline produces: the operations after the detector are applied, not
     only the detector's raw output.

   Flat files carry PhenoTypic metadata embedded and no figures.

``--process-format {tiff,zarr}``
   Output format of ``--mode process``; rejected in other modes. The default
   depends on ``--layer``: ``zarr`` for ``rgb`` and ``gray``, ``tiff`` for
   ``detect_mat`` (a float TIFF) and ``objmap`` (a 16-bit PNG). An explicit
   ``zarr`` is refused for ``--layer objmap`` (NGFF has no standalone
   label-image form) and for ``--layer detect_mat`` (PhenoTypic's store writer
   needs an ``rgb`` or ``gray`` primary series). A pipeline whose embedder
   runs in process mode needs a store output, so it refuses ``tiff``.
   Changing the format between invocations of one run never reuses outputs of
   the other kind: the format is part of each image's work id.

``--njobs N``
   Number of parallel jobs for local execution. Default: ``-1`` (all cores).
   Each worker is its own process and loads its own copy of any model the
   pipeline runs: a ``MeasureDinoEmbedding`` with ``size="base"`` holds about
   350 MB per worker (90 MB for ``small``, 1.2 GB for ``large``).

``--force-local``
   Ignore any ``--slurm`` options and run locally. The CLI already runs
   locally unless ``--slurm`` is given.

``--dry-run``
   Validate, run the run preflight and preview the processing plan, then exit
   without changing anything under ``--output`` or submitting a job.
   Supported by ``full`` and ``process``; rejected by ``measure`` and
   ``recompile``. ``--mode migrate --dry-run`` validates without rewriting
   scientific files or creating lifecycle state in the target; with
   ``--slurm`` it submits its validation chain and exits ``4``.

``--sample N``
   Process only N random images per dataset (for testing). Rejected by
   ``--mode measure`` and with ``--image-manifest``.

``--random-seed SEED``
   Random seed for ``--sample`` reproducibility.

``--durable-writes / --no-durable-writes``
   Whether each image store is ``fsync``-ed before it is promoted to its final
   path. Unset, it is auto-detected: on when the process runs inside a SLURM
   job (``SLURM_JOB_ID`` or ``SLURM_CPUS_PER_TASK`` is set), off otherwise. The
   resolved mode is logged at run start. ``fsync`` protects against node loss,
   power failure and a filesystem crash, not against a walltime kill, which
   the kernel survives; pass ``--no-durable-writes`` when a cluster job writes
   to fast local scratch and that risk is acceptable. Rejected with
   ``--mode recompile`` and ``--mode migrate``, which write no image store from
   a pipeline.

``--drop-originals``
   Do not keep a copy of the decoded source pixels in the image stores of a
   forward run. Accepted only with ``--mode full``. A continuation must use
   the same setting as the run it continues.

Continuation and Recovery
-------------------------

Compatible full and process invocations continue automatically when run again.
Staged GPU runs select Stage 1, 2, or 3 from the per-image store, the Stage-2
signal under ``.phenotypic/progress/``, and the Stage-3 completion marker.
A continuation must match the run it continues: the same pipeline contents,
``--input``, ``--image-manifest``, image type and grid, ``--bit-depth``,
``--detect-mode``, ``--layer``, ``--drop-originals``, ``--overlay-alpha`` and
``--no-dataset-column``. A mismatch stops with
``Error: Cannot continue - <what differs>`` (exit ``1``); start over with
``--restart`` or ``--overwrite``.

``--retry-failures``
   Include exact terminal scientific failures for the current computation in
   addition to unfinished images. It does not clear failure history. Rejected
   by ``--mode measure``.

``--restart``
   Clear current machine state and start a new lifecycle. Rejected by
   ``--mode measure``; mutually exclusive with ``--overwrite``.

``--overwrite``
   Reprocess all images after deleting the output directory contents.
   Rejected by ``--mode measure`` and by an in-place process run (``--output``
   equal to ``--input``), where it would delete the run's own inputs. Both
   ``--restart`` and ``--overwrite`` refuse to run when the delete would reach
   one of the run's own inputs (``--input``, ``--pipeline``, ``--metadata``,
   ``--image-manifest``), even under ``--skip-validation``.

``--checkpoint-interval N``
   Insert checkpoint tasks every N images in SLURM arrays. Default:
   auto-estimate.

SLURM Options
-------------

``--slurm KEY=VALUE``
   Pass SLURM scheduling parameters as repeated key-value pairs (e.g.,
   ``--slurm slurm_partition=compute --slurm mem_gb=16 --slurm time=120``).
   Use the ``slurm_`` prefix for standard SBATCH directives, or the convenience
   keys ``mem_gb`` and ``time``. ``time`` (and ``slurm_time``) takes positive
   integer minutes, ``HH:MM:SS`` or ``D-HH:MM:SS``; any other form is a usage
   error. The deprecated ``time_min`` key is auto-migrated to ``time``.

SLURM runs return as soon as their jobs are submitted, with exit code ``4``
(``SUBMITTED``). The CLI prints a submission summary and monitoring
information; the dependent finalizer publishes aggregated outputs and the
completion marker when the jobs finish. Exit code ``4`` means only that the
jobs were queued, not that any image was processed. To block until the run
ends and receive its outcome as an exit code, run
:ref:`phenotypic-wait <cli-phenotypic-wait>`; otherwise follow the printed
scheduler commands and the run's completion evidence before starting work that
consumes its outputs. Migration submissions also exit ``4`` and print a
terminal-status file whose verdict their finalizer writes;
``phenotypic-wait`` does not serve ``--mode migrate``. The ``--wait`` option of
``python -m phenotypic`` was removed in version 0.21.0 and has no replacement
option; ``phenotypic-wait`` is a separate, read-only command. See
:ref:`cli-exit-codes` for every code.

GPU Staging Options
-------------------

A pipeline containing a ``GpuDetector`` runs as three stages (CPU preprocess →
resident-model GPU detect → CPU measure). A run whose embeddings are deferred
with ``--embed-stage`` adds a GPU Stage 4 after each image's store is final.
These flags tune the GPU stages.

On SLURM, an epoch-fenced dependent controller submits additional Stage-2
arrays while retryable images lack a complete Stage-2 signal. It replaces worker
signal/self-requeue behavior. Dynamic controller, array, Stage-3, and finalizer
job IDs are recorded in the run ledger for monitoring and cancellation.

``--gpu-slurm KEY=VALUE``
   SBATCH resources of the GPU stages (Stage 2 and Stage 4), repeated like
   ``--slurm``. Inherits and deltas over ``--slurm`` (the CPU profile for
   Stages 1 and 3), so put a separate GPU partition or account here; auto-adds
   ``slurm_gpus_per_node=1``. An explicit ``slurm_gpus_per_node=0`` requests
   no GPU, running the GPU stage on a CPU partition.

``--gpu-shards N``
   Parallel tasks of the GPU stages (Stage 2 and Stage 4), one whole GPU each.
   SLURM-only; ignored locally.
   Default: 1.

``--gpu-workers-per-gpu W``
   Reserved for future per-GPU replica packing. The current staged worker runs
   one resident model per GPU shard. Default: 1.

``--embed-stage {auto,gpu,inline}``
   Where the pipeline's ``MeasureDinoEmbedding`` entries run. Default:
   ``auto``.

   - ``gpu``: the per-image core measures everything else and writes the
     store; a GPU Stage 4 then embeds each finished store and only then
     publishes the image's record.
   - ``inline``: the embedders run beside the other measurers.
   - ``auto``: resolved once, before anything is written. It gives ``gpu``
     only for a SLURM run that already has a GPU profile: a ``GpuDetector``
     in the pipeline or ``--gpu-slurm`` in ``--mode full``, and only
     ``--gpu-slurm`` in ``--mode measure``. A local run, ``--mode process``,
     an embedder pinned to ``device="cpu"`` and an embedder that is not a
     ``MeasureDinoEmbedding`` all give ``inline`` (the last two with a note
     naming the ``meas`` key). A continuation adopts the stage its run
     recorded, whatever ``auto`` would resolve to now.

   Refused with a usage error, even under ``--skip-validation``: ``gpu`` with
   ``--mode process``; ``gpu`` with an embedder pinned to ``device="cpu"`` or
   one that is not a ``MeasureDinoEmbedding``; a continuation whose explicit
   ``--embed-stage`` differs from the recorded stage; and a SLURM continuation
   of a ``gpu`` run with no GPU profile. A local ``--embed-stage gpu`` on a
   machine with no usable CUDA device stops with exit ``1`` before Stage 1
   writes anything. To move a finished run's embeddings to the GPU, re-embed it
   with ``--mode measure --embed-stage gpu``. See
   :doc:`Embed colonies on GPUs </how_to/pages/embeddings>`.

Migrate Options
---------------

Accepted only with ``--mode migrate``; every other mode refuses them with a
usage error.

``--delete-sources``
   Delete each legacy HDF (``.h5``) and external measurement Parquet source of
   a full run once a value-level re-read verifies the published store. The
   only irreversible step of a migration; without it every source is kept.
   Refused for a direct-store or process-tree target, which has no legacy
   source to reclaim. See
   :doc:`Migrate legacy results and provenance </how_to/pages/migrate_ome_zarr>`.

``--revert``
   Undo a previous migration by renaming the retained legacy marker trees
   (under ``.phenotypic/legacy-v2/``) back over the current ones. Refuses,
   with exit ``1``, when nothing is retained or an image gained a record the
   retained trees do not cover. It converts nothing and runs locally, so it
   refuses ``--dry-run``, ``--delete-sources``, ``--slurm`` and an explicit
   ``--njobs``.

Output Options
--------------

``--overlay-alpha FLOAT``
   Alpha transparency of the label overlay (0.0-1.0). Default: 0.3.

``--no-dataset-column``
   Exclude the ``Metadata_Dataset`` column from
   ``master_measurements.parquet``. The column is included by default.

``--metadata PATH``
   A ``.csv`` or ``.tsv`` table (the delimiter follows the suffix; any other
   suffix is refused with a usage error) to left-join onto the measurements
   mirror on shared columns. The run keeps a byte-for-byte copy under the same
   suffix, ``deliverables/metadata.csv`` or ``deliverables/metadata.tsv``. Every
   CSV row survives: one that matches no measured object is kept with null
   measurements and ``QC_MetadataOnly`` set to ``true``, so strains that were
   never detected stay visible instead of being silently dropped. Measurement
   rows with no matching CSV row *are* dropped. The join lands on
   ``deliverables/measurements.tsv`` and ``measurements.parquet`` and their
   derivatives — the per-feature and per-category splits and
   ``<AnalysisClass>`` tables are TSV only. No run writes ``measurements.csv``
   any more; a re-finalize into an older folder deletes the ``.csv`` twins it
   replaces, ``measurements.csv`` included, and never ``metadata.*`` or
   ``error_analysis.csv``.
   ``master_measurements.parquet`` stays a clean, metadata-free archive.
   (The master is Parquet only: ``master_measurements.csv`` was removed, since
   the un-joined archive is not the file a human opens.)
   Metadata headers are normalized in memory to ``Metadata_<Label>``. Recompile
   never mutates this external file; its regenerated bundle-owned metadata copy
   is canonical.

``--study PATH``
   Optional ``study.yaml`` of REMBI Study-level fields (Title, License, Author,
   ...) folded into ``deliverables/rembi.yaml``; overrides constant
   ``Metadata_*`` columns. Applies to ``full`` and ``measure`` modes only; it
   has no effect in ``recompile``, ``process`` or ``migrate`` mode.

``--no-qc``
   Skip the QC compute step in finalize. QC otherwise runs whenever the pipeline
   has a non-empty ``qc`` section, writing the ``qc/`` artifact and resetting
   GUI review progress.

``--skip-validation``
   Skip the execution-config check, the pipeline load check and the run
   preflight. Refusals that protect ``--output`` still apply, among them a
   GPU detector the staged engine cannot run, a ``--restart``/``--overwrite``
   that would delete the run's inputs, the ``--embed-stage`` refusals and the
   in-place process refusals.

.. _cli-phenotypic-wait:

``phenotypic-wait``: Wait for a SLURM Run
-----------------------------------------

A SLURM run exits ``4`` the moment it is queued. ``phenotypic-wait`` blocks
until that run has ended, then exits with the code the run would have returned
locally, so a shell script, a workflow engine or a
:doc:`DVC stage </how_to/pages/dvc>` can act on the outcome without parsing
logs.

.. code-block:: bash

   # Launch the submission and wait for it (one command, e.g. a DVC stage)
   uv run phenotypic-wait --output out -- python -m phenotypic -i data -o out \
       -p pipeline.pht-pipe.json --slurm slurm_partition=intel

   # Wait for a run that was submitted separately
   uv run phenotypic-wait --output out

``-o, --output OUTPUT_DIR``
   The run's ``--output`` directory. Required. Without ``--`` it must already
   exist; with ``--`` the submit command may create it.

``--poll-seconds SECONDS``
   Seconds between polls of the scheduler and the run state. Default: ``60``.

``--timeout-seconds SECONDS``
   Give up after this many seconds and exit ``6``. Nothing is cancelled, and
   the limit bounds the wait, never the submit. Default: wait indefinitely.

``--accept-failures``
   Exit ``0`` instead of ``3`` when the run finished with terminal image
   failures, after printing how many. It applies to a waited run and to a
   submit that ran locally, and maps **only** a final ``3``.

``-- SUBMIT_COMMAND...``
   Everything after ``--`` is the submit command, run without a shell. If it
   exits ``4``, the waiter waits for the run; any other code is returned as-is,
   without waiting. If a job of ``--output`` is already running, the submit is
   skipped and the waiter attaches to that run. The command is refused with
   exit ``2`` before it runs when nothing follows ``--``, when it runs
   ``--mode migrate``, or when its ``-o``/``--output`` names a different
   directory from ``--output``.

The waiter never aggregates, publishes or cancels anything, and it returns only
once every job of the submission has ended, including the trailing recovery
controller. It does not serve ``--mode migrate``.

.. _cli-exit-codes:

Exit Codes
----------

The exit code is a contract: a script or a DVC stage can act on it without
parsing logs, and its values never change. They are the members of
``phenotypic.sdk_.RunExitCode``. Code ``2`` is not a member: it is
Click's own code for a usage error. This section is the reference for every
code; the :ref:`DVC how-to <dvc-exit-codes>` and the
:doc:`GPU embedding how-to </how_to/pages/embeddings>` summarise what the
codes mean for their own workflows.

``python -m phenotypic``
~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 6 24 70

   * - Code
     - Name
     - Meaning
   * - ``0``
     - ``COMPLETE``
     - The run finished and no image failed terminally. Also returned by a
       forward ``--dry-run`` (``full`` or ``process``, local or SLURM), which
       submits and writes nothing, and by a continuation that finds nothing
       left to do and no recorded failure.
   * - ``1``
     - ``ERROR``
     - A runtime or configuration error stopped the run. Examples: a run
       preflight error (nothing under ``--output`` was changed); a
       continuation whose pipeline contents changed; another SLURM run of the
       same ``--output`` still live; a local staged run whose outputs were not
       fully published (``STAGED FINALIZATION FAILED``); a local Stage 4 with
       no usable CUDA device, stopped on node or model state, or with images
       still pending; a local ``--mode measure`` whose required deliverables
       could not be published; a failed local ``--mode migrate``.
   * - ``2``
     - (Click usage error)
     - A refused option or combination, reported as one usage-error line
       before anything under ``--output`` is written. This includes values
       checked after parsing (``--slurm``/``--gpu-slurm`` ``KEY=VALUE`` pairs
       and ``time=``, ``--ext``, a ``--metadata`` that is not ``.csv`` or
       ``.tsv``) and the refusals ``--skip-validation`` does not skip (a GPU
       detector in an unstageable position, a grid preset unlike
       ``--nrows``/``--ncols``, the ``--embed-stage`` refusals, the in-place
       process refusals).
   * - ``3``
     - ``COMPLETE_WITH_FAILURES``
     - The run finished, but at least one image failed terminally and is left
       out of the published outputs (in ``--mode process``, it has no
       exported layer). The count is the run's, not the invocation's: a plain
       re-run skips recorded failures and exits ``3`` again, until
       ``--retry-failures`` retries them. A ``--mode recompile`` over a run
       that carries a terminal failure also exits ``3``. A local
       ``--mode measure`` exits ``3`` when an image's re-measure failed in that
       invocation.
   * - ``4``
     - ``SUBMITTED``
     - The run was submitted to SLURM and has not finished. **Every SLURM
       submission** exits ``4``: ``full``, ``measure``, ``process`` and staged
       GPU runs, a SLURM ``--mode recompile`` (or a forward run whose only
       remaining work is one), a submitted ``--mode migrate``, and a SLURM
       ``--mode migrate --dry-run``, which submits its validation chain. Use
       ``phenotypic-wait`` to wait for the outcome.
   * - ``5``
     - ``ENDED_UNPUBLISHED``
     - Returned only by ``phenotypic-wait``; see below.
   * - ``6``
     - ``WAIT_TIMEOUT``
     - Returned only by ``phenotypic-wait``; see below.
   * - ``130``
     - (interrupted)
     - The run was interrupted (Ctrl-C).

Which codes each mode can return, besides ``2`` and ``130``:

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * - Mode
     - Local
     - With ``--slurm``
   * - ``full``
     - ``0``, ``3``, ``1``; ``--dry-run``: ``0``
     - ``4``; ``--dry-run``: ``0``; a continuation with nothing left: ``0``
       or ``3``
   * - ``measure``
     - ``0``, ``3``, ``1``
     - ``4``
   * - ``process``
     - ``0``, ``3``, ``1``; ``--dry-run``: ``0``
     - ``4``; ``--dry-run``: ``0``; a continuation with nothing left: ``0``
       or ``3``
   * - ``recompile``
     - ``0``, ``3``, ``1``
     - ``4``; ``0`` or ``3`` when nothing needed SLURM and the recompile ran
       locally
   * - ``migrate``
     - ``0``, ``1``
     - ``4``, ``--dry-run`` included; read the verdict from the
       terminal-status file the submission prints

.. _cli-wait-exit-codes:

``phenotypic-wait``
~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 10 90

   * - Code
     - Meaning
   * - ``0``
     - This submission published and no image failed terminally; or a final
       ``3`` mapped by ``--accept-failures``.
   * - ``3``
     - This submission published, some images failed terminally, every
       accepted image has a result (a success or a terminal failure), and the
       published outputs still cover the run. Also: every image failed, so
       nothing was published; a ``--mode measure`` resubmission whose own jobs
       recorded a failure; a ``--mode process`` run with failures.
   * - ``5``
     - No job is alive and the run **ended without finishing**. The waiter
       prints one line saying why; the lines are listed below.
   * - ``6``
     - ``--timeout-seconds`` elapsed. Nothing is cancelled.
   * - ``1``
     - Polling failed five times in a row (an unreadable state file, a
       scheduler command that raises). Each failure is printed and retried
       first. Nothing is cancelled.
   * - ``130``
     - The waiter was interrupted while waiting. Nothing is cancelled; the run
       goes on, and the same command attaches to it again.
   * - ``2``
     - A usage error: nothing after ``--``, a submit with ``--mode migrate``, a
       submit whose output differs from ``--output``, or (without ``--``) an
       ``--output`` that does not exist.
   * - the submit's code
     - In the launch form, a submit that does not exit ``4`` has its own code
       returned unchanged (``0``, ``1``, ``2``, ``3``, …), with no waiting. A
       submit killed by signal N gives ``128 + N``; one that cannot be found
       gives ``127``, and one that cannot be executed ``126``. Interrupting the
       waiter while the submit runs waits for the submit and returns its code.

``--accept-failures`` changes only a final ``3``; every other code, including
a ``5``, is left alone.

When the waiter exits ``5`` it prints one of these lines, checked in this order
(``<logs>`` is ``<output>/.phenotypic/logs/slurm``):

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Line printed
     - What happened, and what to do
   * - ``phenotypic-wait: N accepted image(s) have neither a success nor a
       terminal failure record, so the run did not finish. Re-run the same
       command to process them.``
     - Some images were never attempted or never finished: an array task
       killed before it wrote a result, Stage-1/Stage-3 tasks that kept dying,
       or a Stage-4 round that stalled. Re-run the same command.
   * - ``phenotypic-wait: this submission ended unfinished: <reason> The
       finalizer log under <logs> names each image.``
     - The finalizer closed its own pass unfinished, for example a SLURM
       ``--mode measure`` pass that left images neither re-measured nor
       recorded as failed. ``<reason>`` is the finalizer's own message.
   * - ``phenotypic-wait: the published outputs leave out <stores>, because
       their stores declare no table the finalizer can project (its log under
       <logs> says why).`` followed by a remedy
     - The finalizer published, but excluded the named stores. Re-measure
       them with ``--mode measure``; for a pipeline that reads reference
       metadata, which ``--mode measure`` refuses, re-run those stores' images
       with ``--restart``. The line says which applies.
   * - ``phenotypic-wait: this submission published, but its published
       outputs no longer cover the run: images verified after it published,
       or the metadata, pipeline or input set changed. Re-run the same
       command.``
     - The publication is out of date. Re-run the same command.
   * - ``phenotypic-wait: output has N failed image(s) and a master from an
       earlier run, so it cannot be read as finished; re-run with
       --retry-failures until an image verifies, or start over with
       --overwrite.``
     - Every image failed after a ``--restart``, which keeps
       ``deliverables/``, so an earlier run's master is still there. The
       finalizer did its job, and a plain re-run leaves the output as it is.
       Re-run with ``--retry-failures`` until an image verifies, or start over
       with ``--overwrite``.
   * - ``phenotypic-wait: this submission was cancelled before it published.
       Re-run the same command to finish the run.``
     - The run was cancelled. Re-run the same command to finish it.
   * - ``phenotypic-wait: no job is alive and this submission published
       nothing, so its finalizer failed or never ran; see the finalizer log
       under <logs> for why. Re-run the same command once that cause is
       fixed.``
     - The finalizer failed (for example it ran out of memory, or refused an
       unreadable embedding) or never ran. Fix the cause the log names, then
       re-run the same command.

Two details:

- **After cancelling a SLURM run and continuing it locally, use the CLI's own
  exit code.** The waiter binds the run's lifecycle generation at its first
  poll, a local run writes none, so the waiter keeps following the cancelled
  generation and can exit ``5`` although the local run exits ``3``.
- **"Published" means published by this submission.** A resubmission whose
  finalizer dies is not read as finished because an earlier run's outputs
  still match.

Tuning CLI
==========

PhenoTypic also ships a hyperparameter-tuning engine, launched as
``uv run phenotypic-tune``. It searches an ``ImagePipeline``'s parameters with
``run``, infers a reviewable search space with ``auto-space``, and republishes a
completed distributed run with ``finalize``. The ``tpe``, ``cmaes``, ``gp``, and
``nsga2`` strategies require the optional ``tune`` extra (``uv sync --extra tune``);
``grid`` and ``random`` work out of the box. ``python -m phenotypic.tune`` remains
an equivalent module invocation.

See the :doc:`tuning how-to </how_to/pages/tuning>` for an end-to-end walkthrough and
the :doc:`distributed HPCC guide </how_to/pages/tune_distributed_hpcc>` for the
shared-journal SLURM flow.

``run`` — run a tuning spec
---------------------------

.. code-block:: bash

   uv run phenotypic-tune run SPEC_JSON -i INPUT_DIR [OPTIONS]

Path Options
~~~~~~~~~~~~

``SPEC_JSON``
   Positional. Path to a ``tuning_spec.json`` describing the search space, scorer,
   and budget.

``-i, --input INPUT_DIR``
   Directory of plate images to tune against. Required.

``-o, --output OUTPUT_DIR``
   Directory where tuning results are written.

Search Options
~~~~~~~~~~~~~~

``--strategy {grid,random,tpe,cmaes,gp,nsga2}``
   Override the spec's strategy. ``grid``/``random`` use the built-in configs;
   ``tpe``/``cmaes``/``gp``/``nsga2`` build an ``OptunaConfig`` (needs the ``tune``
   extra).

``--n-trials N``
   Trial-budget override.

``--screen`` / ``--no-screen``
   Enable or disable the two-round screening freeze. Default: ``--no-screen``.

Storage Options
~~~~~~~~~~~~~~~

``--storage-url URL``
   Optuna storage URL. Resolution is command-line URL, tuning-spec URL,
   ``$PHENOTYPIC_TUNE_STORAGE_URL``, then the mode default: run-local SQLite
   locally or an absolute run-local ``journal://`` URL for ``--slurm``.
   Password-bearing URLs are rejected.

Distributed Options
~~~~~~~~~~~~~~~~~~~

``--slurm [KEY=VALUE]``
   Submit a distributed worker array and one terminal ``afterany`` finalizer
   instead of running locally. It may be repeated as ``--slurm KEY=VALUE`` for
   SBATCH settings. A Slurm Optuna run defaults to a shared journal; explicit
   SQLite storage is rejected before run artifacts are created.

``--n-workers N``
   Number of SLURM array workers in the fleet (``--slurm`` only). When unset,
   defaults to ``min(8, n_trials)`` (or 4 if no trial budget is known). The
   fleet shares the one ``--n-trials`` budget rather than multiplying it.

``--slurm-partition NAME``
   SLURM partition for the worker fleet (``--slurm`` only). When unset the
   ``#SBATCH --partition`` directive is omitted (cluster default).

``--slurm-mem MEM``
   SLURM ``--mem`` for each worker (``--slurm`` only), e.g. ``8G``.

``--slurm-time HMS``
   SLURM ``--time`` wall-clock limit for each worker (``--slurm`` only), e.g.
   ``04:00:00``.

Robust-Eval Options
~~~~~~~~~~~~~~~~~~~

``--held-out-fraction F``
   Override the spec's held-out fraction: the target share of plates reserved for the
   generalization pass.

``--cv-group COL``
   Override the held-out grouping column. When unset, the spec value (then the count
   scorer's ``groupby[0]``) is inferred.

``auto-space`` — infer a search space
-------------------------------------

.. code-block:: bash

   uv run phenotypic-tune auto-space PIPELINE_JSON [OPTIONS]

``PIPELINE_JSON``
   Positional. Path to a pipeline JSON created with ``pipeline.to_json()``.

``-o, --output OUTPUT_DIR``
   Directory where the inferred search space is written.

``--unattended``
   Reserved: skip the interactive review prompt (currently a no-op).

``finalize`` — republish a distributed study
--------------------------------------------

.. code-block:: bash

   uv run phenotypic-tune finalize OUTPUT_DIR [--force]

``OUTPUT_DIR``
   Positional. Existing distributed tune output directory. The command opens
   its recorded backing store without creating one, requires the recorded
   terminal-trial budget and a valid winner, then republishes the durable
   tuning outputs. It refuses an active lifecycle generation.

``--force``
   Cancel the recorded generation first, then continue only after scheduler
   quiescence and zero unresolved scheduler tokens are proven. Successful
   re-finalization is byte-identical to the existing publication.
