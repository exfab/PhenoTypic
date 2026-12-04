from pathlib import Path

import pytest

from phenotypic import ImagePipeline
from phenotypic.analysis import ExpectedVsDetectedCount
from phenotypic.detect import OtsuDetector
from phenotypic.enhance import BlurGauss
from phenotypic._gui.shell._sandbox import SandboxRoot
from phenotypic._gui.tune._setup_authoring import (
    SetupDraftCache,
    SetupPathResolution,
    authored_content_fingerprint,
    authored_setup_spec_path,
    build_authored_setup_spec,
    build_setup_draft,
    load_pipeline_or_spec,
    resolve_setup_path,
    setup_draft_from_store,
    setup_path_payload,
    setup_path_resolution_from_store,
    write_authored_setup_spec,
    write_setup_draft,
)
from phenotypic.tune import (
    Evaluator,
    Fixed,
    Knob,
    SearchSpace,
    TuningSpec,
    infer_search_space,
)
from phenotypic.tune.score import QCScorer
from phenotypic.tune.strategy import GridConfig, RandomConfig
from phenotypic.tune._spec import Budget
from phenotypic.tune.targets import Param


def _metadata(path: Path) -> Path:
    delimiter = "\t" if path.suffix == ".tsv" else ","
    path.write_text(
        f"Metadata_ImageName{delimiter}Object_Label\n"
        + "\n".join(f"plate{delimiter}{i}" for i in range(96)),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("suffix", [".csv", ".tsv"])
def test_write_authored_setup_spec_uses_path_backed_qc_scorer(tmp_path: Path, suffix: str):
    pipeline_path = tmp_path / "pipeline.json.pht-pipe"
    pipeline_path.write_text(
        ImagePipeline(ops=[BlurGauss(sigma=2.0), OtsuDetector()]).to_json(),
        encoding="utf-8",
    )
    metadata_path = _metadata(tmp_path / f"layout{suffix}")

    written = write_authored_setup_spec(
        sandbox_root=tmp_path,
        pipeline_or_spec_path=pipeline_path,
        metadata_path=metadata_path,
    )

    assert written.name.endswith(".setup.pht-tune.json")
    assert ".phenotypic-gui" in str(written)
    reloaded = load_pipeline_or_spec(written)
    assert isinstance(reloaded, TuningSpec)
    assert isinstance(reloaded.scorer, QCScorer)
    assert reloaded.scorer.availability() is True
    assert reloaded.scorer.check.metadata == str(metadata_path)
    assert reloaded.search_space.knobs


def test_setup_groupby_normalizes_bare_generic_metadata_reference(
    tmp_path: Path,
) -> None:
    pipeline_path = tmp_path / "pipeline.json.pht-pipe"
    pipeline_path.write_text(
        ImagePipeline(ops=[BlurGauss(sigma=2.0), OtsuDetector()]).to_json(),
        encoding="utf-8",
    )
    metadata_path = tmp_path / "layout.csv"
    metadata_path.write_text(
        "Metadata_ImageName,Foo,Object_Label\nplate,control,1\n",
        encoding="utf-8",
    )

    result = build_authored_setup_spec(
        pipeline_or_spec_path=pipeline_path,
        metadata_path=metadata_path,
        metadata_groupby=["Foo"],
    )

    assert result.is_valid
    assert result.spec is not None
    assert result.spec.scorer.check.groupby == ["Metadata_Foo"]


def test_setup_groupby_preserves_qualified_object_locator() -> None:
    from phenotypic._gui.tune._setup_authoring import (
        _normalize_setup_metadata_groupby,
    )

    assert _normalize_setup_metadata_groupby("batch_id") == "Metadata_batch_id"
    assert _normalize_setup_metadata_groupby("Object_Label") == "Object_Label"
    assert (
        _normalize_setup_metadata_groupby("ExternalMeasure_BatchKey")
        == "ExternalMeasure_BatchKey"
    )


def test_setup_groupby_batch_id_matches_metadata_layout_normalization(
    tmp_path: Path,
) -> None:
    pipeline_path = tmp_path / "pipeline.json.pht-pipe"
    pipeline_path.write_text(
        ImagePipeline(ops=[BlurGauss(sigma=2.0), OtsuDetector()]).to_json(),
        encoding="utf-8",
    )
    metadata_path = tmp_path / "layout.csv"
    metadata_path.write_text(
        "Metadata_ImageName,batch_id,Object_Label\nplate,batch-a,1\n",
        encoding="utf-8",
    )

    result = build_authored_setup_spec(
        pipeline_or_spec_path=pipeline_path,
        metadata_path=metadata_path,
        metadata_groupby=["batch_id"],
    )

    assert result.is_valid
    assert result.spec is not None
    assert result.spec.scorer.check.groupby == ["Metadata_batch_id"]


def test_write_authored_setup_spec_requires_metadata_file(tmp_path: Path):
    pipeline_path = tmp_path / "pipeline.json.pht-pipe"
    pipeline_path.write_text(
        ImagePipeline(ops=[BlurGauss(sigma=2.0), OtsuDetector()]).to_json(),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError):
        write_authored_setup_spec(
            sandbox_root=tmp_path,
            pipeline_or_spec_path=pipeline_path,
            metadata_path=tmp_path / "missing.csv",
        )


def test_write_authored_setup_spec_preserves_existing_spec_search_space(
    tmp_path: Path,
):
    metadata_path = _metadata(tmp_path / "layout.csv")
    original = TuningSpec(
        pipeline=ImagePipeline(ops=[BlurGauss(sigma=2.0), OtsuDetector()]),
        search_space=SearchSpace(
            knobs=(
                Knob(
                    target=Param(op=0, field="sigma"),
                    domain=Fixed(value=2.5),
                ),
            )
        ),
        scorer=QCScorer(
            check=ExpectedVsDetectedCount(
                metadata=str(metadata_path),
                groupby=["Metadata_ImageName"],
            )
        ),
        evaluator=Evaluator(),
        strategy=GridConfig(),
        budget=Budget(),
    )
    spec_path = tmp_path / "existing.json.pht-tune"
    original_json = original.model_dump_json()
    spec_path.write_text(original_json, encoding="utf-8")

    written = write_authored_setup_spec(
        sandbox_root=tmp_path,
        pipeline_or_spec_path=spec_path,
        metadata_path=None,
    )

    assert written.name.endswith(".setup.pht-tune.json")
    assert spec_path.read_text(encoding="utf-8") == original_json
    reloaded = TuningSpec.model_validate_json(written.read_text(encoding="utf-8"))
    assert reloaded.search_space == original.search_space
    assert type(reloaded.scorer) is type(original.scorer)
    assert reloaded.scorer.check.metadata == str(metadata_path)
    assert reloaded.scorer.check.groupby == ["Metadata_ImageName"]
    assert reloaded.strategy == original.strategy
    assert reloaded.budget == original.budget
    assert reloaded.evaluator == original.evaluator


def test_existing_spec_replaces_scorer_only_when_requested(tmp_path: Path):
    original_metadata = _metadata(tmp_path / "original.csv")
    replacement_metadata = _metadata(tmp_path / "replacement.csv")
    original = TuningSpec(
        pipeline=ImagePipeline(ops=[BlurGauss(sigma=2.0), OtsuDetector()]),
        search_space=SearchSpace(
            knobs=(
                Knob(
                    target=Param(op=0, field="sigma"),
                    domain=Fixed(value=2.5),
                ),
            )
        ),
        scorer=QCScorer(
            check=ExpectedVsDetectedCount(
                metadata=str(original_metadata),
                groupby=["Metadata_ImageName"],
            )
        ),
        evaluator=Evaluator(),
        strategy=RandomConfig(seed=7, n_trials=13),
        budget=Budget(n_trials=11, max_failures=2),
    )
    spec_path = tmp_path / "existing.json.pht-tune"
    spec_path.write_text(original.model_dump_json(), encoding="utf-8")

    written = write_authored_setup_spec(
        sandbox_root=tmp_path,
        pipeline_or_spec_path=spec_path,
        metadata_path=replacement_metadata,
        replace_scorer=True,
    )

    reloaded = TuningSpec.model_validate_json(written.read_text(encoding="utf-8"))
    assert reloaded.scorer.check.metadata == str(replacement_metadata)
    assert reloaded.scorer.check.metadata != str(original_metadata)
    assert reloaded.search_space == original.search_space
    assert reloaded.strategy == original.strategy
    assert reloaded.budget == original.budget


def test_build_authored_setup_spec_reports_all_validation_issues(tmp_path: Path):
    pipeline = ImagePipeline(ops=[BlurGauss(sigma=2.0), OtsuDetector()])
    pipeline_path = tmp_path / "pipeline.json.pht-pipe"
    pipeline_path.write_text(pipeline.to_json(), encoding="utf-8")
    first_knob = infer_search_space(pipeline).knobs[0]

    result = build_authored_setup_spec(
        pipeline_or_spec_path=pipeline_path,
        metadata_path=None,
        edits={
            first_knob.key: {
                "low": 10,
                "high": 1,
                "tunable": True,
            }
        },
    )

    assert result.spec is None
    assert any("Metadata is required" in issue for issue in result.issues)
    assert any("high" in issue or "greater" in issue for issue in result.issues)


def test_setup_path_precedence_and_same_path_reselection(tmp_path: Path):
    sandbox = SandboxRoot.from_path(tmp_path)
    typed = tmp_path / "typed.json.pht-pipe"
    picked = tmp_path / "picked.json.pht-pipe"
    shared = tmp_path / "shared.json.pht-pipe"
    for path in (typed, picked, shared):
        path.write_text(ImagePipeline(ops=[]).to_json(), encoding="utf-8")

    first_payload = setup_path_payload(sandbox, picked, kind="pipeline")
    second_payload = setup_path_payload(sandbox, picked, kind="pipeline")
    assert first_payload is not None
    assert second_payload is not None
    assert first_payload["selection_id"] != second_payload["selection_id"]

    stale_shared = dict(setup_path_payload(sandbox, shared, kind="pipeline") or {})
    stale_shared["sandbox_fingerprint"] = "stale-sandbox"
    typed_resolution = resolve_setup_path(
        sandbox=sandbox,
        kind="pipeline",
        typed_path=str(typed),
        picker_payload=first_payload,
        shared_payload=stale_shared,
    )
    assert typed_resolution.path == typed
    assert typed_resolution.source == "typed"

    picker_resolution = resolve_setup_path(
        sandbox=sandbox,
        kind="pipeline",
        typed_path="",
        picker_payload=first_payload,
        shared_payload=str(shared),
    )
    assert picker_resolution.path == picked
    assert picker_resolution.source == "picker"

    shared_payload = setup_path_payload(sandbox, shared, kind="pipeline")
    shared_resolution = resolve_setup_path(
        sandbox=sandbox,
        kind="pipeline",
        typed_path="",
        picker_payload=None,
        shared_payload=shared_payload,
    )
    assert shared_resolution.path == shared
    assert shared_resolution.source == "shared"

    stale_resolution = resolve_setup_path(
        sandbox=sandbox,
        kind="pipeline",
        typed_path="",
        picker_payload=None,
        shared_payload=stale_shared,
    )
    assert stale_resolution.path is None
    assert stale_resolution.source == "unset"


def test_setup_path_keeps_selected_v1_and_v2_shared_descriptors_compatible(
    tmp_path: Path,
) -> None:
    sandbox = SandboxRoot.from_path(tmp_path)
    pipeline = tmp_path / "selected.json.pht-pipe"
    pipeline.write_text(ImagePipeline(ops=[]).to_json(), encoding="utf-8")
    v1 = {
        "version": 1,
        "path": str(pipeline),
        "relative_path": pipeline.name,
    }
    v2 = setup_path_payload(sandbox, pipeline, kind="pipeline")
    assert v2 is not None
    v2_without_selection_id = dict(v2)
    v2_without_selection_id.pop("selection_id")

    for descriptor in (v1, v2_without_selection_id):
        resolution = resolve_setup_path(
            sandbox=sandbox,
            kind="pipeline",
            typed_path="",
            picker_payload=None,
            shared_payload=descriptor,
        )
        assert resolution.path == pipeline
        assert resolution.source == "shared"


def test_setup_path_store_is_rechecked_against_the_sandbox(
    tmp_path: Path,
) -> None:
    sandbox = SandboxRoot.from_path(tmp_path)
    escaped = setup_path_resolution_from_store(
        {
            "path": str(tmp_path.parent / "outside.json.pht-pipe"),
            "source": "typed",
            "issues": [],
        },
        sandbox=sandbox,
        kind="pipeline",
    )

    assert escaped.path is None
    assert any("escapes" in issue for issue in escaped.issues)


def test_setup_draft_is_the_revisioned_validated_write_authority(
    tmp_path: Path,
) -> None:
    pipeline_path = tmp_path / "pipeline.json.pht-pipe"
    pipeline = ImagePipeline(ops=[BlurGauss(sigma=2.0), OtsuDetector()])
    pipeline_path.write_text(pipeline.to_json(), encoding="utf-8")
    metadata_path = _metadata(tmp_path / "layout.csv")
    first_knob = infer_search_space(pipeline).knobs[0]
    base = build_setup_draft(
        pipeline=SetupPathResolution(pipeline_path, "typed"),
        metadata=SetupPathResolution(metadata_path, "typed"),
    )
    edited = build_setup_draft(
        pipeline=SetupPathResolution(pipeline_path, "typed"),
        metadata=SetupPathResolution(metadata_path, "typed"),
        edits={
            first_knob.key: {
                "low": 1.5,
                "high": 3.5,
                "tunable": True,
            }
        },
    )

    cache = SetupDraftCache()
    receipt = cache.publish(edited)
    restored = setup_draft_from_store(receipt, cache=cache)
    assert restored == edited
    assert set(receipt) == {"version", "handle", "revision"}
    assert "spec_json" not in receipt
    assert base.is_valid is True
    assert edited.is_valid is True
    assert base.revision != edited.revision
    assert base.source_revision == edited.source_revision

    written = write_setup_draft(sandbox_root=tmp_path, draft=edited)
    assert written.name.endswith(".setup.pht-tune.json")
    reloaded = TuningSpec.model_validate_json(written.read_text(encoding="utf-8"))
    edited_knob = next(
        knob for knob in reloaded.search_space.knobs if knob.key == first_knob.key
    )
    assert edited_knob.domain.low == 1.5
    assert edited_knob.domain.high == 3.5


def test_setup_draft_write_rejects_source_changed_after_validation(
    tmp_path: Path,
) -> None:
    pipeline_path = tmp_path / "pipeline.json.pht-pipe"
    pipeline_path.write_text(
        ImagePipeline(ops=[BlurGauss(sigma=2.0), OtsuDetector()]).to_json(),
        encoding="utf-8",
    )
    metadata_path = _metadata(tmp_path / "layout.csv")
    draft = build_setup_draft(
        pipeline=SetupPathResolution(pipeline_path, "typed"),
        metadata=SetupPathResolution(metadata_path, "typed"),
    )
    pipeline_path.write_text(
        ImagePipeline(ops=[BlurGauss(sigma=4.0), OtsuDetector()]).to_json(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="changed after Setup validation"):
        write_setup_draft(sandbox_root=tmp_path, draft=draft)


def test_authored_targets_and_descriptors_bind_content_not_only_stem(
    tmp_path: Path,
) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    metadata = _metadata(tmp_path / "layout.csv")
    pipeline = ImagePipeline(ops=[BlurGauss(sigma=2.0), OtsuDetector()])
    first = first_dir / "pipeline.json.pht-pipe"
    second = second_dir / "pipeline.json.pht-pipe"
    first.write_text(pipeline.to_json(), encoding="utf-8")
    second.write_text(pipeline.to_json(), encoding="utf-8")

    first_authored = write_authored_setup_spec(
        sandbox_root=tmp_path,
        pipeline_or_spec_path=first,
        metadata_path=metadata,
    )
    second_authored = write_authored_setup_spec(
        sandbox_root=tmp_path,
        pipeline_or_spec_path=second,
        metadata_path=metadata,
    )

    assert first_authored != second_authored
    assert first_authored.name.startswith("pipeline.json-")
    assert authored_content_fingerprint(first_authored)


def test_the_preset_writer_uses_the_canonical_suffix(tmp_path: Path):
    """The GUI preset is written under the canonical name (spec PA6)."""
    source = tmp_path / "plate_pipeline.pht-pipe.json"
    source.write_text("{}", encoding="utf-8")

    path = authored_setup_spec_path(
        sandbox_root=tmp_path, source_path=source, authored_content=""
    )

    assert path.name.endswith(".setup.pht-tune.json")
    assert not path.name.endswith(".json.pht-tune")


@pytest.mark.parametrize("name", ["existing.pht-tune.json", "existing.json.pht-tune"])
def test_load_pipeline_or_spec_reads_both_typed_tune_names_as_a_spec(
    tmp_path: Path, name: str
):
    spec = TuningSpec(
        pipeline=ImagePipeline(ops=[BlurGauss(sigma=2.0), OtsuDetector()]),
        search_space=SearchSpace(
            knobs=(Knob(target=Param(op=0, field="sigma"), domain=Fixed(value=2.5)),)
        ),
        scorer=QCScorer(
            check=ExpectedVsDetectedCount(
                metadata=str(_metadata(tmp_path / "layout.csv")),
                groupby=["Metadata_ImageName"],
            )
        ),
        evaluator=Evaluator(),
        strategy=GridConfig(),
        budget=Budget(),
    )
    path = tmp_path / name
    path.write_text(spec.model_dump_json(), encoding="utf-8")

    assert isinstance(load_pipeline_or_spec(path), TuningSpec)


def test_load_pipeline_or_spec_reads_a_plain_json_as_a_pipeline(tmp_path: Path):
    path = tmp_path / "pipeline.json"
    path.write_text(ImagePipeline(ops=[OtsuDetector()]).to_json(), encoding="utf-8")

    assert isinstance(load_pipeline_or_spec(path), ImagePipeline)
