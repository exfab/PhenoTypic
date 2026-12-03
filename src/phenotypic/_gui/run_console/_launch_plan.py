"""The run console's launch plan: every question the form asks before a launch.

One pure, Dash-free function, :func:`launch_plan`, answers them all from the
form's values (#283 PR B, spec PB2, PB3 and PB5's static refusals, as
amended in §12):

- the stage the CLI will embed in, and the hint under the embed control;
- whether the GPU section shows (and so whether its tokens are sent);
- whether the embed control is enabled;
- what blocks Run, each a complete display line, in the CLI's order;
- whether Validate is allowed.

The decision itself is the CLI's: :func:`decide_embed_stage` runs R1, the
resolution, R2 and, for a continuation, U12 adoption and R3, with the CLI's
own GPU-profile rule. Nothing here restates a rule the CLI owns. The one
callback that writes the plan's fields and the launch seam both ask it, so a
click racing a form change is refused before anything is allocated.

**Costs.** A pipeline is loaded once per file version: :func:`pipeline_facts`
caches its frozen :class:`PipelineFacts` on ``(path, st_mtime_ns,
st_size)``, never the mutable ``ImagePipeline``. A continuation's recorded
stage is a plain read of the state's ``config`` block
(:func:`phenotypic.sdk_.recorded_embed_stage`), cached on the state file's
stat the same way.

Every ``phenotypic._cli`` import sits inside the function that uses it (lazy
entry points), and this module imports no ``dash``.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import TYPE_CHECKING, Callable, NamedTuple, cast

if TYPE_CHECKING:
    from phenotypic._cli._cli_embed_stage import (
        EmbedStage,
        EmbedStageDecision,
        EmbedStageFacts,
        EmbedStageRequest,
    )
    from phenotypic._cli._cli_preflight import RunMode
    from phenotypic.sdk_ import RecordedEmbedStage

#: The Run blocker for a measure launch whose output holds no run.
MEASURE_NEEDS_A_RUN = (
    "Measure re-measures an existing output; choose a folder a previous run wrote"
)
#: The refusal alert's prefix for a refusal about the pipeline.
PIPELINE_REFUSAL_PREFIX = "This pipeline cannot be run: "

_EMBED_STAGE_REQUESTS = ("auto", "gpu", "inline")


class PipelineFacts(NamedTuple):
    """What the launch plan needs from one version of a pipeline file, frozen.

    Attributes:
        embed: The embed-stage facts (:func:`embed_stage_facts`).
        gpu_detector_refusal: The staged engine's refusal of a ``GpuDetector``
            placement (``UnstageableGpuDetectorError``), or ``None``.
        measure_reference_paths: The tree paths of the reference-metadata
            operations a ``--mode measure`` run would execute.
        reference_columns: ``ImagePipeline.reference_columns()`` as
            ``((operation path, (column, ...)), ...)``, in its order.
    """

    embed: EmbedStageFacts
    gpu_detector_refusal: str | None
    measure_reference_paths: tuple[str, ...]
    reference_columns: tuple[tuple[str, tuple[str, ...]], ...]


class LaunchPlan(NamedTuple):
    """The form's pre-launch answers (:func:`launch_plan`).

    Attributes:
        stage: Where the CLI would embed, or ``None`` when the decision is
            refused or the pipeline cannot be read.
        hint: The line under the embed control: under Auto, ``"Auto →
            <stage>"`` and the CLI's notes; otherwise the notes alone, or
            ``""``.
        gpu_section_visible: Whether the GPU section shows. While hidden, its
            tokens are never sent and never count as a GPU profile (I10). It
            also shows while the U12 refusal blocks Run, because that refusal
            asks for the ``--gpu-slurm`` the section holds.
        embed_control_enabled: Whether the pipeline has an in-scope embedder.
        blockers: What blocks Run, in the CLI's order, each a complete line.
            The alert shows the first, as the CLI would stop there.
        validate_allowed: Whether Validate (a dry run) is allowed.
    """

    stage: EmbedStage | None
    hint: str
    gpu_section_visible: bool
    embed_control_enabled: bool
    blockers: tuple[str, ...]
    validate_allowed: bool


def _load_pipeline_facts(path: Path) -> PipelineFacts | None:
    """Load *path* once and keep only its facts; ``None`` when it does not load."""
    from phenotypic._cli import _cli_embed_stage
    from phenotypic._cli._cli_reference import reference_operation_paths
    from phenotypic._cli._cli_validation import (
        UnstageableGpuDetectorError,
        find_gpu_detectors,
    )

    # Without submitted_sha256: the launch plan certifies nothing, it reads.
    pipeline = _cli_embed_stage.load_pipeline_or_none(path)
    if pipeline is None:
        return None
    try:
        try:
            find_gpu_detectors(pipeline)
            refusal = None
        except UnstageableGpuDetectorError as exc:
            refusal = str(exc)
        return PipelineFacts(
            embed=_cli_embed_stage.embed_stage_facts(pipeline),
            gpu_detector_refusal=refusal,
            measure_reference_paths=tuple(reference_operation_paths(pipeline, "measure")),
            reference_columns=tuple(
                (str(op_path), tuple(columns))
                for op_path, columns in pipeline.reference_columns().items()
            ),
        )
    # A pipeline that loads but cannot be walked is the CLI validation's to
    # report, as one that does not load is: no fact, no blocker. The GPU
    # detector walk is inside this `try` too, so only its refusal is a fact
    # (review-prb-pb1-pb3 M5); `KeyError` is `pipeline_slot_of`'s ambiguity.
    except (OSError, ValueError, TypeError, AttributeError, ImportError, KeyError):
        return None


@functools.lru_cache(maxsize=8)
def _pipeline_facts_cached(path: str, mtime_ns: int, size: int) -> PipelineFacts | None:
    """:func:`_load_pipeline_facts`, once per file version (the key's stat fields)."""
    del mtime_ns, size  # the cache key only
    return _load_pipeline_facts(Path(path))


def pipeline_facts(path_value: object) -> PipelineFacts | None:
    """The facts of the pipeline file *path_value* names, loaded once per file version.

    Args:
        path_value: The form's pipeline path, as given (it may be anything).

    Returns:
        ``None`` for no path, a file that cannot be read, or a pipeline that
        does not load; the CLI's validation reports those in its own words.
    """
    if not isinstance(path_value, (str, os.PathLike)) or not os.fspath(path_value):
        return None
    path = Path(path_value)
    try:
        stat = path.stat()
    except (OSError, ValueError):
        return None
    if not path.is_file():
        return None
    return _pipeline_facts_cached(str(path), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=8)
def _recorded_stage_cached(
    output_dir: str, mtime_ns: int, size: int
) -> RecordedEmbedStage | None:
    """:func:`phenotypic.sdk_.recorded_embed_stage`, once per state-file version."""
    from phenotypic.sdk_ import recorded_embed_stage

    del mtime_ns, size  # the cache key only
    return recorded_embed_stage(Path(output_dir))


def _recorded_stage(output_dir: Path) -> RecordedEmbedStage | None:
    """The run's recorded stage, or ``None`` when *output_dir* holds no state."""
    from phenotypic.sdk_ import resolve_processing_state_path

    try:
        stat = resolve_processing_state_path(output_dir).stat()
    except (OSError, ValueError):
        return None
    return _recorded_stage_cached(str(output_dir), stat.st_mtime_ns, stat.st_size)


def _gpu_slurm_given(text: object) -> bool:
    """Whether the GPU section's text holds a token, parsed as the form parses it."""
    from phenotypic._gui.run_console._state import _parse_key_value_lines

    try:
        return bool(_parse_key_value_lines(text, field_name="GPU-stage SLURM"))
    except ValueError:
        # The seam's state_from_controls reports the same text at launch.
        return False


def _gpu_section_visible(
    facts: PipelineFacts, requested: EmbedStageRequest, mode: RunMode
) -> bool:
    """Today's Stage-2 rule, or Stage 4 would run if a GPU profile were given (spec PB2)."""
    import click

    from phenotypic._cli._cli_embed_stage import decide_embed_stage

    if mode == "full" and facts.embed.has_gpu_detector:
        return True
    try:
        probe = decide_embed_stage(
            facts.embed, requested, mode=mode, is_slurm=True,
            gpu_slurm_given=True, recorded=None, continuing=False,
        )
    except click.UsageError:
        # Hidden; the refusal itself comes from the plan's own decision.
        return False
    return probe.stage == "gpu"


def _a_profile_cures_it(decide: Callable[[bool], EmbedStageDecision]) -> bool:
    """Whether the refused decision passes given a GPU profile.

    That is the U12 refusal (lead's call on L1's I10 gap): no other refusal
    (R1, the gate, R2, R3) depends on the profile, and the decision a profile
    makes pass adopts ``gpu``.
    """
    import click

    try:
        decide(True)
    except click.UsageError:
        return False
    return True


def _measure_output_blocker(output_dir: Path | None) -> str | None:
    """The measure-mode output check (spec PB5): a folder a previous run wrote."""
    from phenotypic._gui.shell._runs_registry import _output_holds_a_run

    # _output_holds_a_run is False for a missing folder and for a file, too.
    if output_dir is None or not _output_holds_a_run(output_dir):
        return MEASURE_NEEDS_A_RUN
    return None


def _measure_reference_blocker(facts: PipelineFacts) -> str | None:
    """The CLI's refusal of a reference-metadata pipeline in measure mode, as a line."""
    import click

    from phenotypic._cli._cli_reference import refuse_measuring_reference_pipeline

    if not facts.measure_reference_paths:
        return None
    try:
        refuse_measuring_reference_pipeline(facts.measure_reference_paths)
    except click.UsageError as exc:
        return PIPELINE_REFUSAL_PREFIX + exc.message
    return None  # pragma: no cover - the refusal always raises


def _hint(requested: EmbedStageRequest, stage: EmbedStage, lines: list[str]) -> str:
    if requested == "auto":
        return "; ".join([f"Auto → {stage}", *lines])
    return "; ".join(lines)


def launch_plan(
    *,
    pipeline_path: object,
    cli_mode: object,
    exec_mode: object,
    embed_stage: object,
    gpu_slurm_text: object,
    output_dir: Path | None,
) -> LaunchPlan:
    """Answer every pre-launch question of the run console's form.

    Rules (spec PB2, PB3, PB5, as amended in §12):

    - ``embed_control_enabled``: the pipeline has an in-scope embedder.
    - ``validate_allowed``: full mode (the CLI refuses ``--dry-run`` with
      ``--mode measure``).
    - ``gpu_section_visible``: on SLURM, a ``GpuDetector`` in full mode
      (Stage 2), or Stage 4 would run if a GPU profile were given, or the
      decision is refused and a GPU profile would cure it (U12: a
      continuation recorded ``gpu`` under Auto with no profile).
    - A GPU profile is given only while the section shows and its text
      holds a token, so a hidden token never counts (I10).
    - ``stage``/``hint``: :func:`decide_embed_stage`, continuing only in full
      mode over an output holding a processing state (the console has no
      ``--restart`` or ``--overwrite``; measure is never a continuation).
    - ``blockers``: in full mode, the ``GpuDetector`` placement refusal, then
      the decision's refusal (R2, the gate, R3, U12); in measure mode, the
      output check, the reference-pipeline refusal, then the decision's
      refusal (R2). A pipeline refusal carries the alert's prefix; the output
      line stands alone.

    Args:
        pipeline_path: The form's pipeline path.
        cli_mode: ``"full"`` or ``"measure"``; anything else reads as full.
        exec_mode: ``"local"`` or ``"slurm"``.
        embed_stage: ``"auto"``, ``"gpu"`` or ``"inline"``; anything else
            reads as auto.
        gpu_slurm_text: The GPU section's ``key=value`` lines.
        output_dir: The output directory, **already resolved inside the
            sandbox** by the caller (the form store is client-writable), or
            ``None``.

    Returns:
        The plan. Never raises for a form value; a pipeline that cannot be
        read gives no pipeline blocker.
    """
    import click

    from phenotypic._cli._cli_embed_stage import decide_embed_stage

    mode: RunMode = "measure" if cli_mode == "measure" else "full"
    is_slurm = exec_mode == "slurm"
    requested = cast(
        "EmbedStageRequest", embed_stage if embed_stage in _EMBED_STAGE_REQUESTS else "auto"
    )
    blockers: list[str] = []
    if mode == "measure":
        output_blocker = _measure_output_blocker(output_dir)
        if output_blocker is not None:
            blockers.append(output_blocker)

    facts = pipeline_facts(pipeline_path)
    if facts is None:
        return LaunchPlan(
            stage=None, hint="", gpu_section_visible=False,
            embed_control_enabled=False, blockers=tuple(blockers),
            validate_allowed=mode == "full",
        )

    if mode == "full" and facts.gpu_detector_refusal is not None:
        blockers.append(PIPELINE_REFUSAL_PREFIX + facts.gpu_detector_refusal)
    if mode == "measure":
        reference_blocker = _measure_reference_blocker(facts)
        if reference_blocker is not None:
            blockers.append(reference_blocker)

    visible = is_slurm and _gpu_section_visible(facts, requested, mode)
    recorded = (
        _recorded_stage(output_dir) if mode == "full" and output_dir is not None else None
    )

    def _decide(gpu_slurm_given: bool) -> EmbedStageDecision:
        return decide_embed_stage(
            facts.embed,
            requested,
            mode=mode,
            is_slurm=is_slurm,
            gpu_slurm_given=gpu_slurm_given,
            recorded=None if recorded is None else recorded.stage,
            continuing=recorded is not None,
        )

    stage: EmbedStage | None = None
    hint = ""
    try:
        try:
            decision = _decide(visible and _gpu_slurm_given(gpu_slurm_text))
        except click.UsageError:
            # The U12 refusal (a SLURM continuation recorded ``gpu`` under
            # Auto, with no GPU profile) asks for ``--gpu-slurm``: show the
            # section so the user can enter it, then decide with what it
            # holds. Only a refusal a GPU profile would cure shows it.
            if not is_slurm or not _a_profile_cures_it(_decide):
                raise
            visible = True
            decision = _decide(_gpu_slurm_given(gpu_slurm_text))
    except click.UsageError as exc:
        blockers.append(PIPELINE_REFUSAL_PREFIX + exc.message)
    else:
        stage = decision.stage
        lines = list(decision.notes)
        if decision.adopted_note is not None:
            lines.append(decision.adopted_note)
        hint = _hint(requested, stage, lines)
    return LaunchPlan(
        stage=stage,
        hint=hint,
        gpu_section_visible=visible,
        embed_control_enabled=bool(facts.embed.embedders),
        blockers=tuple(blockers),
        validate_allowed=mode == "full",
    )
