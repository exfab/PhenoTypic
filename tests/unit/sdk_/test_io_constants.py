"""Tests for the shared CLI ↔ GUI artifact-layout constants module."""
from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from typing import get_args

import pytest

from phenotypic.sdk_ import (
    DELIVERABLES_METADATA_CSV,
    DIR_MEASUREMENTS,
    DIR_OVERLAYS,
    DIR_PROGRESS,
    DIR_RESULTS,
    JOB_METADATA_JSON,
    MANIFEST_JSON,
    MASTER_MEASUREMENTS_PARQUET,
    MEASUREMENTS_CSV,
    MEASUREMENTS_PARQUET,
    BEST_PIPELINE_JSON,
    CONFIG_SUFFIX_COLOR_CHECKER,
    CONFIG_SUFFIX_OPERATION,
    CONFIG_SUFFIX_PIPELINE,
    CONFIG_SUFFIX_TUNING,
    CONFIG_SUFFIXES,
    LEGACY_JSON_SUFFIX,
    LEGACY_TYPED_CONFIG_SUFFIXES,
    PIPELINE_JSON,
    PIPELINE_CONFIG_SUFFIXES,
    PROCESSING_EVENTS_LOG,
    PROCESSING_STATE_JSON,
    TUNING_CONFIG_SUFFIXES,
    TUNING_SPEC_JSON,
    BundleLayout,
    ChunkManifestKey,
    ChunkStateKey,
    DashboardManifestKey,
    EnvVar,
    JobMetadataKey,
    ModulePath,
    checkpoint_lock_filename,
    chunk_parquet_filename,
    dashboard_html_path,
    dataset_measurements_dir,
    dataset_overlays_dir,
    dataset_results_dir,
    overlays_dir,
    default_output_dir_name,
    deliverables_dir,
    event_log_path,
    ensure_typed_json_suffix,
    has_config_suffix,
    job_metadata_path,
    manifest_json_path,
    matches_any_suffix,
    master_measurements_parquet_path,
    measurements_by_category_dir,
    measurements_by_feature_dir,
    measurements_csv_path,
    measurements_parquet_path,
    metadata_csv_deliverable_path,
    pipeline_json_path,
    processing_state_path,
    progress_dir,
    readme_md_path,
    resolve_execution_mode,
    resolve_pipeline_config_path,
    resolve_tuning_spec_path,
    results_dir,
    shard_parquet_filename,
    task_status_filename,
    task_status_path,
)
from phenotypic.sdk_.constants_ import IMAGE_TYPES
from phenotypic.sdk_.typing_ import (
    CheckpointType,
    ExecutionMode,
    FailureSource,
    ImageTypeName,
    ProcessingStatus,
    RecompileTaskType,
)

#: The store-publication tokens here are measured differently by path and
#: by held handle, and only Windows makes those two disagree -- so this
#: module must reach the tests-windows-platform-io PR job, which selects
#: with `-m platform_io` and deselects everything unmarked.
pytestmark = pytest.mark.platform_io


# ---------------------------------------------------------------------------
# Enum ↔ Literal alignment (the only paired Enum + Literal in this PR)
# ---------------------------------------------------------------------------


class TestEnumLiteralAlignment:
    def test_image_type_literal_covers_base_and_grid_enum_values(self) -> None:
        """The CLAUDE.md-mandated alignment test for IMAGE_TYPES ↔ ImageTypeName.

        Both ``IMAGE_TYPES.BASE`` and ``IMAGE_TYPES.GRID`` cross CLI/GUI
        boundary code as bare strings; the Literal alias enforces them
        at type-check time. This test fails the day someone renames an
        Enum value without updating the Literal (or vice versa).
        """
        literal_values = set(get_args(ImageTypeName))
        enum_values = {IMAGE_TYPES.BASE.value, IMAGE_TYPES.GRID.value}
        assert enum_values.issubset(literal_values), (
            f"ImageTypeName Literal does not cover IMAGE_TYPES.BASE / GRID — "
            f"literal has {literal_values}, enum has {enum_values}"
        )

    def test_image_type_literal_get_args_returns_only_image_and_gridimage(self) -> None:
        """``get_args(ImageTypeName)`` returns the documented two-tuple.

        Note: ``Literal`` aliases are erased at runtime — there is no actual
        runtime rejection of arbitrary strings. This test asserts the
        introspectable contract (what type-checkers see), not runtime
        validation.
        """
        literal_values = set(get_args(ImageTypeName))
        assert literal_values == {"Image", "GridImage"}

    def test_image_type_literal_subset_of_enum_guards_widening(self) -> None:
        """Catches accidental Literal widening (e.g. someone adding ``"Crop"``
        to ``ImageTypeName`` without a matching ``IMAGE_TYPES`` entry).

        Pairs with :meth:`test_image_type_literal_covers_base_and_grid_enum_values`
        which guards the other direction (Enum-value rename).
        """
        literal_values = set(get_args(ImageTypeName))
        enum_values = {m.value for m in IMAGE_TYPES}
        assert literal_values.issubset(enum_values), (
            f"ImageTypeName has values not in IMAGE_TYPES enum — "
            f"literal extra: {literal_values - enum_values}"
        )


# ---------------------------------------------------------------------------
# Other Literal alias sanity checks (no Enum partner — just that get_args works)
# ---------------------------------------------------------------------------


class TestLiteralAliases:
    def test_execution_mode_values(self) -> None:
        assert set(get_args(ExecutionMode)) == {"local", "slurm"}

    def test_processing_status_values(self) -> None:
        assert set(get_args(ProcessingStatus)) == {"started", "completed", "failed"}

    def test_recompile_task_type_values(self) -> None:
        assert set(get_args(RecompileTaskType)) == {"measurements", "overlay", "finalize"}

    def test_checkpoint_type_values(self) -> None:
        assert set(get_args(CheckpointType)) == {"manifest", "finalize"}

    def test_failure_source_values(self) -> None:
        assert set(get_args(FailureSource)) == {"python", "slurm"}


class TestCompositeBlendLiteral:
    """``CompositeBlend`` is the serialized ``CompositeScorer.blend`` value set."""

    def test_members_are_the_two_supported_blends(self):
        from typing import get_args

        from phenotypic.sdk_.typing_ import CompositeBlend

        assert set(get_args(CompositeBlend)) == {"tchebycheff", "weighted_mean"}

    def test_exported_from_tune_package(self):
        # The blend is a public field value set; it must be importable where the
        # scorer is, or GUI / from_json callers cannot name it.
        from typing import get_args

        from phenotypic.tune.score import CompositeBlend

        assert "tchebycheff" in get_args(CompositeBlend)


# ---------------------------------------------------------------------------
# Filename / dirname constants — concrete-value sanity
# ---------------------------------------------------------------------------


class TestFilenameConstants:
    def test_master_measurements_filenames(self) -> None:
        assert MASTER_MEASUREMENTS_PARQUET == "master_measurements.parquet"

    def test_the_master_csv_constant_is_gone(self) -> None:
        """D8: the master is parquet-only, and the name went with the file.

        A constant left behind after its artifact is deleted is how a later
        caller reintroduces the write.
        """
        import phenotypic.sdk_ as sdk_

        assert not hasattr(sdk_, "MASTER_MEASUREMENTS_CSV")
        assert not hasattr(sdk_, "master_measurements_csv_path")
        assert not hasattr(sdk_, "load_master_measurements")

    def test_measurements_mirror_filenames(self) -> None:
        assert MEASUREMENTS_CSV == "measurements.csv"
        assert MEASUREMENTS_PARQUET == "measurements.parquet"

    def test_bundle_layout_resolves_plots_inside_deliverables_base(
        self, tmp_path: Path
    ) -> None:
        layout = BundleLayout(
            deliverables_base=tmp_path / "portable-bundle",
            output_root=None,
        )

        assert layout.plots_dir == tmp_path / "portable-bundle" / "plots"

    def test_metadata_csv_deliverable_filename(self) -> None:
        assert DELIVERABLES_METADATA_CSV == "metadata.csv"

    def test_pipeline_state_filenames(self) -> None:
        assert PIPELINE_JSON == "pipeline.pht-pipe.json"
        assert TUNING_SPEC_JSON == "tuning_spec.pht-tune.json"
        assert BEST_PIPELINE_JSON == "best_pipeline.pht-pipe.json"
        assert PROCESSING_STATE_JSON == "processing_state.json"

    def test_legacy_pipeline_state_filenames(self) -> None:
        """The old typed and plain names stay readable (spec A1, A3)."""
        from phenotypic.sdk_ import _io_constants as io

        assert io._OLD_TYPED_PIPELINE_JSON == "pipeline.json.pht-pipe"
        assert io._LEGACY_PIPELINE_JSON == "pipeline.json"
        assert io._OLD_TYPED_TUNING_SPEC_JSON == "tuning_spec.json.pht-tune"
        assert io._LEGACY_TUNING_SPEC_JSON == "tuning_spec.json"
        assert io._OLD_TYPED_BEST_PIPELINE_JSON == "best_pipeline.json.pht-pipe"
        assert io._LEGACY_BEST_PIPELINE_JSON == "best_pipeline.json"

    def test_progress_sidecar_filenames(self) -> None:
        assert PROCESSING_EVENTS_LOG == "processing_events.log"
        assert JOB_METADATA_JSON == "job_metadata.json"
        assert MANIFEST_JSON == "manifest.json"


class TestConfigSuffixConstants:
    def test_config_suffix_values(self) -> None:
        assert LEGACY_JSON_SUFFIX == ".json"
        assert CONFIG_SUFFIX_PIPELINE == ".pht-pipe.json"
        assert CONFIG_SUFFIX_OPERATION == ".pht-op.json"
        assert CONFIG_SUFFIX_COLOR_CHECKER == ".pht-cc.json"
        assert CONFIG_SUFFIX_TUNING == ".pht-tune.json"
        assert LEGACY_TYPED_CONFIG_SUFFIXES[CONFIG_SUFFIX_PIPELINE] == ".json.pht-pipe"

    def test_legacy_typed_suffixes_map_every_new_suffix(self) -> None:
        assert dict(LEGACY_TYPED_CONFIG_SUFFIXES) == {
            ".pht-pipe.json": ".json.pht-pipe",
            ".pht-op.json": ".json.pht-op",
            ".pht-cc.json": ".json.pht-cc",
            ".pht-tune.json": ".json.pht-tune",
        }

    def test_config_suffix_groups(self) -> None:
        assert CONFIG_SUFFIXES == frozenset(
            {
                CONFIG_SUFFIX_PIPELINE,
                CONFIG_SUFFIX_OPERATION,
                CONFIG_SUFFIX_COLOR_CHECKER,
                CONFIG_SUFFIX_TUNING,
            }
        )
        assert PIPELINE_CONFIG_SUFFIXES == frozenset(
            {".pht-pipe.json", ".json.pht-pipe", ".json"}
        )
        assert TUNING_CONFIG_SUFFIXES == frozenset(
            {".pht-tune.json", ".json.pht-tune", ".json"}
        )


class TestConfigSuffixHelpers:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("x", "x.pht-pipe.json"),
            ("x.json", "x.pht-pipe.json"),
            ("x.JSON", "x.pht-pipe.JSON"),
            ("x.pht-pipe.json", "x.pht-pipe.json"),
            ("x.PHT-PIPE.JSON", "x.PHT-PIPE.JSON"),
            ("x.json.pht-pipe", "x.json.pht-pipe"),  # explicit old suffix honoured
            ("x.JSON.PHT-PIPE", "x.JSON.PHT-PIPE"),
        ],
    )
    def test_ensure_typed_json_suffix(self, raw: str, expected: str) -> None:
        assert str(ensure_typed_json_suffix(raw, CONFIG_SUFFIX_PIPELINE)) == expected

    @pytest.mark.parametrize(
        ("suffix", "raw", "expected"),
        [
            (CONFIG_SUFFIX_OPERATION, "op.json", "op.pht-op.json"),
            (CONFIG_SUFFIX_OPERATION, "op.json.pht-op", "op.json.pht-op"),
            (CONFIG_SUFFIX_COLOR_CHECKER, "profile", "profile.pht-cc.json"),
            (CONFIG_SUFFIX_TUNING, "spec.json", "spec.pht-tune.json"),
            (CONFIG_SUFFIX_TUNING, "spec.json.pht-tune", "spec.json.pht-tune"),
        ],
    )
    def test_ensure_typed_json_suffix_other_kinds(
        self, suffix: str, raw: str, expected: str
    ) -> None:
        assert str(ensure_typed_json_suffix(raw, suffix)) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            "x.json",
            "x.JSON",
            "x.pht-pipe.json",
            "x.PHT-PIPE.JSON",
            "x.json.pht-pipe",
            "x.JSON.PHT-PIPE",
        ],
    )
    def test_has_config_suffix_is_case_insensitive(self, raw: str) -> None:
        assert has_config_suffix(raw, PIPELINE_CONFIG_SUFFIXES)

    def test_pipeline_suffixes_accept_new_old_and_plain(self) -> None:
        for name in ("p.pht-pipe.json", "p.json.pht-pipe", "p.json"):
            assert matches_any_suffix(name, PIPELINE_CONFIG_SUFFIXES)

    def test_matches_any_suffix_rejects_wrong_typed_config(self) -> None:
        assert matches_any_suffix("pipeline.json.pht-pipe", PIPELINE_CONFIG_SUFFIXES)
        assert matches_any_suffix("legacy.json", PIPELINE_CONFIG_SUFFIXES)
        assert not matches_any_suffix("tuning_spec.json.pht-tune", PIPELINE_CONFIG_SUFFIXES)


class TestDirectoryConstants:
    def test_dir_results(self) -> None:
        assert DIR_RESULTS == "results"

    def test_dir_progress(self) -> None:
        assert DIR_PROGRESS == "progress"

    def test_per_dataset_subdirs(self) -> None:
        assert DIR_MEASUREMENTS == "measurements"
        assert DIR_OVERLAYS == "overlays"


# ---------------------------------------------------------------------------
# Templated filename render functions — round-trip + Final[str] discipline
# ---------------------------------------------------------------------------


class TestTemplatedFilenames:
    def test_task_status_filename_renders(self) -> None:
        assert task_status_filename(0) == "task_0.json"
        assert task_status_filename(42) == "task_42.json"

    def test_shard_parquet_filename_renders(self) -> None:
        assert shard_parquet_filename(0) == "shard_0.parquet"
        assert shard_parquet_filename(7) == "shard_7.parquet"

    def test_chunk_parquet_filename_zero_pads(self) -> None:
        """Chunk filenames must zero-pad to 3 digits — sorts lexicographically."""
        assert chunk_parquet_filename(0) == "chunk_000.parquet"
        assert chunk_parquet_filename(5) == "chunk_005.parquet"
        assert chunk_parquet_filename(123) == "chunk_123.parquet"

    def test_default_output_dir_name_format(self) -> None:
        fixed = datetime(2026, 5, 7, 18, 23, 43)
        assert default_output_dir_name(fixed) == "phenotypic_results_20260507_182343"

    def test_default_output_dir_name_uses_now_when_unset(self) -> None:
        name = default_output_dir_name()
        assert re.match(r"^phenotypic_results_\d{8}_\d{6}$", name)

    def test_checkpoint_lock_filename(self) -> None:
        assert checkpoint_lock_filename("manifest") == ".manifest_lock"
        assert checkpoint_lock_filename("finalize") == ".finalize_lock"


# ---------------------------------------------------------------------------
# Path-helper round-trips — declarative path arithmetic
# ---------------------------------------------------------------------------


class TestPathHelpers:
    @pytest.fixture
    def output(self) -> Path:
        return Path("/tmp/pht_run")

    def test_progress_dir(self, output: Path) -> None:
        assert progress_dir(output) == output / ".phenotypic" / "progress"

    def test_results_dir(self, output: Path) -> None:
        assert results_dir(output) == output / "results"

    def test_event_log_path(self, output: Path) -> None:
        assert event_log_path(output) == output / ".phenotypic" / "processing_events.log"

    def test_processing_state_path(self, output: Path) -> None:
        assert processing_state_path(output) == output / ".phenotypic" / "processing_state.json"

    def test_master_measurements_paths(self, output: Path) -> None:
        deliv = output / "deliverables"
        assert master_measurements_parquet_path(output) == deliv / "master_measurements.parquet"

    def test_measurements_mirror_paths(self, output: Path) -> None:
        deliv = output / "deliverables"
        assert measurements_csv_path(output) == deliv / "measurements.csv"
        assert measurements_parquet_path(output) == deliv / "measurements.parquet"

    def test_metadata_csv_deliverable_path(self, output: Path) -> None:
        deliv = output / "deliverables"
        assert metadata_csv_deliverable_path(output) == deliv / "metadata.csv"

    def test_pipeline_json_path(self, output: Path) -> None:
        assert pipeline_json_path(output) == output / "deliverables" / PIPELINE_JSON

    def test_tuning_spec_path(self, output: Path) -> None:
        from phenotypic.sdk_ import tuning_spec_path

        assert tuning_spec_path(output) == output / "deliverables" / TUNING_SPEC_JSON

    def test_best_pipeline_path(self, output: Path) -> None:
        from phenotypic.sdk_ import best_pipeline_path

        assert best_pipeline_path(output) == output / "deliverables" / BEST_PIPELINE_JSON

    def test_resolve_pipeline_config_path_prefers_typed_existing_file(
        self, tmp_path: Path
    ) -> None:
        typed = tmp_path / "deliverables" / PIPELINE_JSON
        legacy = tmp_path / "deliverables" / "pipeline.json"
        typed.parent.mkdir(parents=True)
        legacy.write_text("legacy", encoding="utf-8")
        typed.write_text("typed", encoding="utf-8")

        assert resolve_pipeline_config_path(tmp_path) == typed

    def test_resolve_pipeline_config_path_falls_back_to_legacy_file(
        self, tmp_path: Path
    ) -> None:
        legacy = tmp_path / "deliverables" / "pipeline.json"
        legacy.parent.mkdir(parents=True)
        legacy.write_text("legacy", encoding="utf-8")

        assert resolve_pipeline_config_path(tmp_path) == legacy

    def test_resolve_pipeline_config_path_returns_typed_path_when_missing(
        self, tmp_path: Path
    ) -> None:
        assert resolve_pipeline_config_path(tmp_path) == (
            tmp_path / "deliverables" / PIPELINE_JSON
        )

    def test_resolve_tuning_spec_path_falls_back_to_legacy_file(
        self, tmp_path: Path
    ) -> None:
        legacy = tmp_path / "deliverables" / "tuning_spec.json"
        legacy.parent.mkdir(parents=True)
        legacy.write_text("legacy", encoding="utf-8")

        assert resolve_tuning_spec_path(tmp_path) == legacy

    def test_resolver_prefers_new_then_old_then_plain(self, tmp_path: Path) -> None:
        d = tmp_path / "deliverables"
        d.mkdir()
        (d / "pipeline.json").write_text("{}")  # legacy name, read path
        assert resolve_pipeline_config_path(tmp_path).name == "pipeline.json"
        (d / "pipeline.json.pht-pipe").write_text("{}")  # legacy name, read path
        assert resolve_pipeline_config_path(tmp_path).name == "pipeline.json.pht-pipe"
        (d / "pipeline.pht-pipe.json").write_text("{}")
        assert resolve_pipeline_config_path(tmp_path).name == "pipeline.pht-pipe.json"

    def test_pipeline_config_candidates_order(self, tmp_path: Path) -> None:
        from phenotypic.sdk_ import pipeline_config_candidates

        d = tmp_path / "deliverables"
        assert pipeline_config_candidates(tmp_path) == (
            d / "pipeline.pht-pipe.json",
            d / "pipeline.json.pht-pipe",
            d / "pipeline.json",
        )

    @pytest.mark.parametrize(
        ("resolver", "candidates", "folder", "stem", "typed"),
        [
            (
                "resolve_tuning_spec_path",
                "tuning_spec_candidates",
                "deliverables",
                "tuning_spec",
                "pht-tune",
            ),
            (
                "resolve_best_pipeline_path",
                "best_pipeline_candidates",
                "deliverables",
                "best_pipeline",
                "pht-pipe",
            ),
            (
                "resolve_phenotypic_cache_pipeline_path",
                "phenotypic_cache_pipeline_candidates",
                ".phenotypic",
                "pipeline",
                "pht-pipe",
            ),
        ],
    )
    def test_other_resolvers_prefer_new_then_old_then_plain(
        self,
        tmp_path: Path,
        resolver: str,
        candidates: str,
        folder: str,
        stem: str,
        typed: str,
    ) -> None:
        import phenotypic.sdk_ as sdk

        resolve = getattr(sdk, resolver)
        d = tmp_path / folder
        new = d / f"{stem}.{typed}.json"
        old = d / f"{stem}.json.{typed}"  # legacy name, read path
        plain = d / f"{stem}.json"  # legacy name, read path
        assert getattr(sdk, candidates)(tmp_path) == (new, old, plain)
        assert resolve(tmp_path) == new
        d.mkdir()
        plain.write_text("{}")
        assert resolve(tmp_path) == plain
        old.write_text("{}")
        assert resolve(tmp_path) == old
        new.write_text("{}")
        assert resolve(tmp_path) == new

    def test_bundle_layout_resolves_old_typed_name(self, tmp_path: Path) -> None:
        layout = BundleLayout(
            deliverables_base=tmp_path / "deliverables", output_root=tmp_path
        )
        old = tmp_path / "deliverables" / "pipeline.json.pht-pipe"  # legacy name, read path
        old.parent.mkdir()
        (old.parent / "pipeline.json").write_text("{}")  # legacy name, read path
        old.write_text("{}")
        assert layout.resolved_pipeline_config_path == old
        new = tmp_path / "deliverables" / "pipeline.pht-pipe.json"
        new.write_text("{}")
        assert layout.resolved_pipeline_config_path == new

    def test_all_three_names_share_one_migration_lock(self, tmp_path: Path) -> None:
        from phenotypic.sdk_ import migration_lock_path

        names = ("pipeline.pht-pipe.json", "pipeline.json.pht-pipe", "pipeline.json")
        assert len({migration_lock_path(tmp_path / n) for n in names}) == 1


    def test_dashboard_html_path(self, output: Path) -> None:
        assert dashboard_html_path(output) == output / "deliverables" / "dashboard.html"

    def test_progress_sidecar_paths(self, output: Path) -> None:
        prog = output / ".phenotypic" / "progress"
        assert job_metadata_path(output) == prog / "job_metadata.json"
        assert manifest_json_path(output) == prog / "manifest.json"

    def test_dataset_subdirs(self, output: Path) -> None:
        assert dataset_results_dir(output, "ds1") == output / "results" / "ds1"
        assert dataset_measurements_dir(output, "ds1") == output / "results" / "ds1" / "measurements"
        assert dataset_overlays_dir(output, "ds1") == output / "deliverables" / "overlays" / "ds1"

    def test_overlays_dir_roots_under_deliverables(self) -> None:
        output = Path("/tmp/out")
        assert overlays_dir(output) == output / "deliverables" / "overlays"

    def test_measurements_by_feature_dir(self, output: Path) -> None:
        assert measurements_by_feature_dir(output) == (
            output / "deliverables" / "measurements_by_feature"
        )

    def test_measurements_by_category_dir(self, output: Path) -> None:
        assert measurements_by_category_dir(output) == (
            output / "deliverables" / "measurements_by_category"
        )

    def test_task_status_path(self, output: Path) -> None:
        assert task_status_path(output, 3) == (
            output / ".phenotypic" / "progress" / "recompile" / "status" / "task_3.json"
        )

    def test_progress_rooted_helpers(self) -> None:
        """Helpers that take ``progress_dir_`` (not ``output_dir``)."""
        from phenotypic.sdk_ import (
            analysis_full_parquet_path,
            checkpoint_lock_path,
            chunk_lock_path,
            chunk_parquet_path,
            chunks_dir,
            recompile_dir,
            recompile_status_dir,
            sentinel_resubmitted_path,
        )

        progress = Path("/tmp/run/progress")
        assert chunks_dir(progress) == progress / "chunks"
        assert recompile_dir(progress) == progress / "recompile"
        assert recompile_status_dir(progress) == progress / "recompile" / "status"
        assert chunk_parquet_path(progress, 5) == progress / "chunks" / "chunk_005.parquet"
        assert checkpoint_lock_path(progress, "manifest") == progress / ".manifest_lock"
        assert checkpoint_lock_path(progress, "finalize") == progress / ".finalize_lock"
        assert chunk_lock_path(progress) == progress / ".chunk_lock"
        assert analysis_full_parquet_path(progress) == progress / "analysis_full.parquet"
        assert sentinel_resubmitted_path(progress) == progress / "sentinel_resubmitted"

    def test_output_rooted_helpers(self, output: Path) -> None:
        """Helpers that take ``output_dir`` (the run root)."""
        from phenotypic.sdk_ import (
            chunk_manifest_path,
            chunk_state_path,
            failures_jsonl_path,
            logs_dir,
            processing_report_html_path,
            slurm_scripts_dir,
        )

        prog = output / ".phenotypic" / "progress"
        assert logs_dir(output) == output / ".phenotypic" / "logs"
        assert slurm_scripts_dir(output) == output / ".phenotypic" / "slurm_scripts"
        assert processing_report_html_path(output) == (
            output / "deliverables" / "processing_report.html"
        )
        assert failures_jsonl_path(output) == prog / "failures.jsonl"
        assert chunk_manifest_path(output) == prog / "chunk_manifest.json"
        assert chunk_state_path(output) == prog / "chunk_state.json"


# ---------------------------------------------------------------------------
# Deliverables layout — the user-facing-output folder cutover
# ---------------------------------------------------------------------------


class TestDeliverablesLayout:
    """All user-facing CLI outputs root under ``<output>/deliverables/``.

    These tests pin the hard cutover: every moved artifact helper composes
    from :func:`deliverables_dir`, while per-image (``results/``) and
    run-state (``processing_state.json``) helpers stay at the output root.
    """

    @pytest.fixture
    def output(self) -> Path:
        return Path("/tmp/pht_run")

    def test_deliverables_dir(self, output: Path) -> None:
        assert deliverables_dir(output) == output / "deliverables"

    def test_readme_md_path(self, output: Path) -> None:
        assert readme_md_path(output) == output / "deliverables" / "README.md"

    def test_all_moved_helpers_root_under_deliverables(self, output: Path) -> None:
        """Every relocated artifact helper resolves under ``deliverables_dir``.

        The day someone reintroduces a root-level write for one of these,
        this loop fails and points at the offending helper by name.
        """
        deliv = deliverables_dir(output)
        moved = {
            "master_measurements_parquet_path": master_measurements_parquet_path,
            "measurements_csv_path": measurements_csv_path,
            "measurements_parquet_path": measurements_parquet_path,
            "measurements_by_feature_dir": measurements_by_feature_dir,
            "measurements_by_category_dir": measurements_by_category_dir,
            "dashboard_html_path": dashboard_html_path,
            "pipeline_json_path": pipeline_json_path,
            "readme_md_path": readme_md_path,
        }
        # processing_report_html is imported function-locally
        from phenotypic.sdk_ import processing_report_html_path

        moved["processing_report_html_path"] = processing_report_html_path

        for name, helper in moved.items():
            resolved = helper(output)
            assert resolved.parent == deliv or resolved == deliv, (
                f"{name} -> {resolved} is not under {deliv}"
            )
            # Belt-and-suspenders: deliverables_dir is an ancestor.
            assert deliv in resolved.parents or resolved.parent == deliv, (
                f"{name} -> {resolved} does not nest under {deliv}"
            )

    def test_per_image_and_state_helpers_stay_at_root(self, output: Path) -> None:
        """``results/`` stays at root; machine-state lives under ``.phenotypic/``.

        Neither is a deliverable: ``results/`` is per-image output at the
        output root, and ``processing_state.json`` now lives in the hidden
        machine-state cache ``<output>/.phenotypic/`` — but never under
        ``deliverables/``.  Overlays have moved to ``deliverables/overlays/``
        and are tested separately.
        """
        assert results_dir(output) == output / "results"
        assert dataset_measurements_dir(output, "ds1") == (
            output / "results" / "ds1" / "measurements"
        )
        assert dataset_overlays_dir(output, "ds1") == output / "deliverables" / "overlays" / "ds1"
        assert processing_state_path(output) == output / ".phenotypic" / "processing_state.json"
        # Per-image results and machine-state do not touch the deliverables folder.
        deliv = deliverables_dir(output)
        assert deliv not in results_dir(output).parents
        assert deliv not in processing_state_path(output).parents


# ---------------------------------------------------------------------------
# Multi-objective Pareto deliverables (Phase 4 chunk C)
# ---------------------------------------------------------------------------


def test_retired_static_analysis_sdk_surface_is_absent() -> None:
    """Removed static-dashboard names are not available through the SDK."""
    import importlib

    sdk = importlib.import_module("phenotypic.sdk_")
    for name in (
        "ANALYSIS_HTML",
        "ANALYSIS_SCATTER_JSON",
        "OVERLAY_MANIFEST_JSON",
        "analysis_html_path",
        "analysis_scatter_json_path",
        "overlay_manifest_path",
        "register",
    ):
        assert not hasattr(sdk, name)


class TestParetoPaths:
    """The ``deliverables/pareto/`` multi-objective artifact paths.

    A multi-objective tune run writes its Pareto front + per-objective winners
    into ``<output>/deliverables/pareto/``; these helpers resolve those paths so
    no caller hand-joins ``"pareto"`` (plan §0b path-helper rule).
    """

    @pytest.fixture
    def output(self) -> Path:
        return Path("/tmp/pht_tune")

    def test_dir_pareto_constant(self) -> None:
        from phenotypic.sdk_._io_constants import DIR_PARETO

        assert DIR_PARETO == "pareto"

    def test_pareto_front_parquet_constant(self) -> None:
        from phenotypic.sdk_._io_constants import PARETO_FRONT_PARQUET

        assert PARETO_FRONT_PARQUET == "pareto_front.parquet"

    def test_pareto_dir_under_deliverables(self, output: Path) -> None:
        from phenotypic.sdk_._io_constants import deliverables_dir, pareto_dir

        assert pareto_dir(output) == deliverables_dir(output) / "pareto"

    def test_pareto_front_parquet_path(self, output: Path) -> None:
        from phenotypic.sdk_._io_constants import (
            pareto_dir,
            pareto_front_parquet_path,
        )

        assert pareto_front_parquet_path(output) == (
            pareto_dir(output) / "pareto_front.parquet"
        )

    def test_pareto_best_pipeline_path_per_objective(self, output: Path) -> None:
        from phenotypic.sdk_._io_constants import (
            pareto_best_pipeline_path,
            pareto_dir,
        )

        assert pareto_best_pipeline_path(output, "Dice") == (
            pareto_dir(output) / "best_Dice.pht-pipe.json"
        )
        assert pareto_best_pipeline_path(output, "s0") == (
            pareto_dir(output) / "best_s0.pht-pipe.json"
        )

    def test_validated_axes_keep_human_names_in_direct_path_helpers(
        self, output: Path
    ) -> None:
        """Central identity validation precedes direct artifact-path rendering."""
        from phenotypic.sdk_ import (
            pareto_best_pipeline_path,
            pareto_importance_path,
        )
        from phenotypic.tune._multi_objective import validate_objective_axes

        axes = validate_objective_axes(("Dice", "IoU"))
        paths = [
            *(pareto_best_pipeline_path(output, axis) for axis in axes),
            *(pareto_importance_path(output, axis) for axis in axes),
        ]

        assert [path.name for path in paths] == [
            "best_Dice.pht-pipe.json",
            "best_IoU.pht-pipe.json",
            "param_importance_Dice.json",
            "param_importance_IoU.json",
        ]
        assert len({path.name.casefold() for path in paths}) == len(paths)

        with pytest.raises(ValueError, match="case-insensitive|casefold|unique"):
            validate_objective_axes(("Dice", "dice"))


    @pytest.mark.parametrize(
        "objective",
        ["", ".", "..", "../escape", r"..\escape", "/absolute", r"C:\escape"],
    )
    def test_pareto_axis_paths_reject_unsafe_components(
        self, output: Path, objective: str
    ) -> None:
        """Both Pareto path helpers must remain contained under their directory."""
        from phenotypic.sdk_ import (
            pareto_best_pipeline_path,
            pareto_importance_path,
        )

        with pytest.raises(ValueError, match="safe filename"):
            pareto_best_pipeline_path(output, objective)
        with pytest.raises(ValueError, match="safe filename"):
            pareto_importance_path(output, objective)

    @pytest.mark.parametrize(
        "objective",
        [
            r"\\server\share",
            "bad<axis",
            "bad>axis",
            'bad"axis',
            "bad:axis",
            "bad|axis",
            "bad?axis",
            "bad*axis",
            "bad\x00axis",
            "bad\x01axis",
            "bad\x1faxis",
            "bad\x7faxis",
            "bad\x80axis",
            "bad\x9faxis",
            "trailing.",
            "trailing ",
            "CON",
            "con.txt",
            "PRN",
            "AUX",
            "NUL",
            "COM1",
            "com9.csv",
            "LPT1",
            "lpt9.json",
            "CONIN$",
            "CONOUT$",
            "COM¹",
            "LPT³.txt",
        ],
    )
    def test_pareto_axis_paths_reject_cross_platform_unsafe_components(
        self, output: Path, objective: str
    ) -> None:
        """Windows-invalid and control names cannot reach either path helper."""
        from phenotypic.sdk_ import (
            pareto_best_pipeline_path,
            pareto_importance_path,
        )

        with pytest.raises(ValueError, match="safe filename"):
            pareto_best_pipeline_path(output, objective)
        with pytest.raises(ValueError, match="safe filename"):
            pareto_importance_path(output, objective)

    def test_pareto_importance_path_per_objective(self, output: Path) -> None:
        from phenotypic.sdk_._io_constants import (
            pareto_dir,
            pareto_importance_path,
        )

        assert pareto_importance_path(output, "Dice") == (
            pareto_dir(output) / "param_importance_Dice.json"
        )
        assert pareto_importance_path(output, "s0") == (
            pareto_dir(output) / "param_importance_s0.json"
        )

    def test_pareto_paths_root_under_deliverables(self, output: Path) -> None:
        from phenotypic.sdk_._io_constants import (
            deliverables_dir,
            pareto_best_pipeline_path,
            pareto_dir,
            pareto_front_parquet_path,
            pareto_importance_path,
        )

        deliv = deliverables_dir(output)
        assert deliv in pareto_dir(output).parents or pareto_dir(output).parent == deliv
        assert deliv in pareto_front_parquet_path(output).parents
        assert deliv in pareto_best_pipeline_path(output, "IoU").parents
        assert deliv in pareto_importance_path(output, "IoU").parents


# ---------------------------------------------------------------------------
# JSON contract key namespace classes
# ---------------------------------------------------------------------------


class TestJsonContractKeys:
    def test_job_metadata_keys(self) -> None:
        assert JobMetadataKey.EXECUTION_MODE == "execution_mode"
        assert JobMetadataKey.START_TIME == "start_time"
        assert JobMetadataKey.INPUT_PATH == "input_path"
        assert JobMetadataKey.METADATA_CSV == "metadata_csv"
        assert JobMetadataKey.SLURM_JOB_IDS == "slurm_job_ids"
        assert JobMetadataKey.CHUNK_JOB_IDS == "chunk_job_ids"
        assert JobMetadataKey.CHUNK_SCRIPTS == "chunk_scripts"
        assert JobMetadataKey.DATASETS == "datasets"
        assert JobMetadataKey.INCLUDE_DATASET_COLUMN == "include_dataset_column"
        assert JobMetadataKey.IMAGE_TASK_MAPPING == "image_task_mapping"

    def test_dashboard_manifest_keys(self) -> None:
        assert DashboardManifestKey.VERSION == "version"
        assert DashboardManifestKey.LAST_UPDATED == "last_updated"
        assert DashboardManifestKey.EXECUTION_MODE == "execution_mode"
        assert DashboardManifestKey.TOTAL_IMAGES == "total_images"
        assert DashboardManifestKey.COMPLETED == "completed"
        assert DashboardManifestKey.FAILED == "failed"
        assert DashboardManifestKey.STARTED == "started"
        assert DashboardManifestKey.PENDING == "pending"
        assert DashboardManifestKey.SUCCESS_RATE == "success_rate"
        assert DashboardManifestKey.IS_COMPLETE == "is_complete"
        assert DashboardManifestKey.START_TIME == "start_time"
        assert DashboardManifestKey.INPUT_PATH == "input_path"
        assert DashboardManifestKey.DATASETS == "datasets"
        assert DashboardManifestKey.FAILURE_CATEGORIES == "failure_categories"
        assert DashboardManifestKey.SLURM_INFO == "slurm_info"

    def test_dashboard_manifest_slurm_info_keys(self) -> None:
        from phenotypic.sdk_ import DashboardManifestSlurmInfoKey

        assert DashboardManifestSlurmInfoKey.CHUNK_SCRIPTS == "chunk_scripts"
        assert DashboardManifestSlurmInfoKey.TOTAL_CHUNKS == "total_chunks"
        assert DashboardManifestSlurmInfoKey.CHUNK_JOB_IDS == "chunk_job_ids"
        assert DashboardManifestSlurmInfoKey.ACTIVE_CHUNKS == "active_chunks"
        assert DashboardManifestSlurmInfoKey.COMPLETED_CHUNKS == "completed_chunks"
        assert DashboardManifestSlurmInfoKey.PENDING_CHUNKS == "pending_chunks"

    def test_chunk_state_keys(self) -> None:
        assert ChunkStateKey.CHUNKED_FILES == "chunked_files"
        assert ChunkStateKey.NEXT_CHUNK_ID == "next_chunk_id"

    def test_chunk_manifest_keys(self) -> None:
        assert ChunkManifestKey.CHUNKS == "chunks"
        assert ChunkManifestKey.ROWS == "rows"
        assert ChunkManifestKey.DATASETS == "datasets"
        assert ChunkManifestKey.TOTAL_ROWS == "total_rows"
        assert ChunkManifestKey.NAME == "name"

    def test_processing_state_keys(self) -> None:
        from phenotypic.sdk_ import ProcessingStateKey

        assert ProcessingStateKey.VERSION == "version"
        assert ProcessingStateKey.PIPELINE_PATH == "pipeline_path"
        assert ProcessingStateKey.INPUT_PATH == "input_path"
        assert ProcessingStateKey.OUTPUT_DIR == "output_dir"
        assert ProcessingStateKey.TIMESTAMP == "timestamp"
        assert ProcessingStateKey.EXECUTION_MODE == "execution_mode"
        assert ProcessingStateKey.LAST_UPDATED == "last_updated"
        assert ProcessingStateKey.DATASETS == "datasets"
        assert ProcessingStateKey.CONFIG == "config"
        assert ProcessingStateKey.COMPLETED == "completed"
        assert ProcessingStateKey.FAILED == "failed"
        assert ProcessingStateKey.STARTED == "started"
        assert ProcessingStateKey.ERRORS == "errors"
        assert ProcessingStateKey.INITIAL_IMAGES == "initial_images"

    def test_processing_state_keys_intentionally_overlap_job_metadata_keys(self) -> None:
        """Some keys are deliberately shared between processing_state.json and
        job_metadata.json so a single field migration applies to both contracts.

        This regression test asserts the overlapping keys keep matching string
        values. If they ever diverge, the cross-file rehydration breaks
        silently — the test forces the divergence to be intentional.
        """
        from phenotypic.sdk_ import ProcessingStateKey

        assert ProcessingStateKey.EXECUTION_MODE == JobMetadataKey.EXECUTION_MODE
        assert ProcessingStateKey.INPUT_PATH == JobMetadataKey.INPUT_PATH
        assert ProcessingStateKey.DATASETS == JobMetadataKey.DATASETS


class TestModulePathConstants:
    def test_post_module_path(self) -> None:
        import importlib

        # Round-trip: the constant must point at a real, importable module
        assert ModulePath.POST == "phenotypic.post"
        assert importlib.import_module(ModulePath.POST) is not None

    def test_analysis_module_path(self) -> None:
        import importlib

        assert ModulePath.ANALYSIS == "phenotypic.analysis"
        assert importlib.import_module(ModulePath.ANALYSIS) is not None


class TestEnvVarConstants:
    def test_slurm_env_var_names(self) -> None:
        assert EnvVar.SCRATCH == "SCRATCH"
        assert EnvVar.SLURM_JOB_ID == "SLURM_JOB_ID"
        assert EnvVar.SLURM_ARRAY_JOB_ID == "SLURM_ARRAY_JOB_ID"
        assert EnvVar.SLURM_ARRAY_TASK_ID == "SLURM_ARRAY_TASK_ID"
        assert EnvVar.SLURM_ARRAY_TASK_COUNT == "SLURM_ARRAY_TASK_COUNT"
        assert EnvVar.SLURM_CPUS_PER_TASK == "SLURM_CPUS_PER_TASK"
        assert EnvVar.SLURM_MEM_PER_NODE == "SLURM_MEM_PER_NODE"


# ---------------------------------------------------------------------------
# resolve_execution_mode — the 5-site copy-paste helper
# ---------------------------------------------------------------------------


class TestReadRunManifest:
    def test_missing_file_returns_none(self, tmp_path: Path) -> None:
        from phenotypic.sdk_ import read_run_manifest

        # progress/manifest.json doesn't exist
        assert read_run_manifest(tmp_path) is None

    def test_valid_manifest_returns_dict(self, tmp_path: Path) -> None:
        import json

        from phenotypic.sdk_ import manifest_json_path, read_run_manifest

        manifest_path = manifest_json_path(tmp_path)
        manifest_path.parent.mkdir(parents=True)
        payload = {"failed": 3, "execution_mode": "slurm"}
        manifest_path.write_text(json.dumps(payload))

        manifest = read_run_manifest(tmp_path)
        assert manifest == payload

    def test_malformed_manifest_returns_none(self, tmp_path: Path) -> None:
        from phenotypic.sdk_ import manifest_json_path, read_run_manifest

        manifest_path = manifest_json_path(tmp_path)
        manifest_path.parent.mkdir(parents=True)
        manifest_path.write_text("{not valid json")

        # Should not raise; should warn and return None
        assert read_run_manifest(tmp_path) is None


class TestLoadImageFromHdf:
    def test_byte_class_attr_is_decoded(self, tmp_path: Path) -> None:
        """HDF attrs from older h5py versions arrive as bytes, not str.

        Regression test for the byte-decode fallback in
        ``_hdf_to_zarr._load_image_from_hdf``. Phase 6 moved the reader and
        its ``phenotypic_class`` constant out of ``_io_constants`` into the
        one module allowed to know the legacy layout; the assertion is
        unchanged. We assert the attribute extraction logic without
        exercising the full Image construction (which requires real image
        data).
        """
        import h5py  # type: ignore[import-untyped]

        from phenotypic.sdk_._hdf_to_zarr import _PHENOTYPIC_CLASS

        hdf_path = tmp_path / "test.h5"
        with h5py.File(hdf_path, "w") as fh:
            fh.attrs[_PHENOTYPIC_CLASS] = b"GridImage"

        with h5py.File(hdf_path, "r") as fh:
            cls_attr = fh.attrs.get(_PHENOTYPIC_CLASS, "Image")

        # h5py returns bytes on some platforms — verify the decode pattern
        if isinstance(cls_attr, bytes):
            cls_attr = cls_attr.decode("utf-8", errors="replace")
        assert cls_attr == "GridImage"


class TestResolveExecutionMode:
    def test_none_defaults_local(self) -> None:
        assert resolve_execution_mode(None) == "local"

    def test_empty_dict_defaults_local(self) -> None:
        assert resolve_execution_mode({}) == "local"

    def test_missing_key_defaults_local(self) -> None:
        assert resolve_execution_mode({"start_time": "2026-05-07"}) == "local"

    def test_explicit_slurm_passes_through(self) -> None:
        assert resolve_execution_mode({"execution_mode": "slurm"}) == "slurm"

    def test_explicit_local_passes_through(self) -> None:
        assert resolve_execution_mode({"execution_mode": "local"}) == "local"

    def test_garbage_value_defaults_local(self) -> None:
        """Unknown values collapse to 'local' rather than raising."""
        assert resolve_execution_mode({"execution_mode": "alien"}) == "local"
        assert resolve_execution_mode({"execution_mode": ""}) == "local"
        assert resolve_execution_mode({"execution_mode": None}) == "local"  # type: ignore[dict-item]


# ---------------------------------------------------------------------------
# .phenotypic machine-state cache layout, resolvers, migrator
# ---------------------------------------------------------------------------


class TestPhenotypicCacheLayout:
    def test_machine_state_roots_under_phenotypic(self) -> None:
        from phenotypic.sdk_ import (
            DIR_PHENOTYPIC,
            event_log_path,
            manifest_json_path,
            phenotypic_cache_dir,
            processing_state_path,
            progress_dir,
        )

        out = Path("/tmp/run")
        assert DIR_PHENOTYPIC == ".phenotypic"
        assert phenotypic_cache_dir(out) == out / ".phenotypic"
        assert progress_dir(out) == out / ".phenotypic" / "progress"
        assert processing_state_path(out) == out / ".phenotypic" / "processing_state.json"
        assert event_log_path(out) == out / ".phenotypic" / "processing_events.log"
        # manifest composes from progress_dir, so it follows the re-root
        assert manifest_json_path(out) == out / ".phenotypic" / "progress" / "manifest.json"

    def test_user_facing_dirs_unchanged(self) -> None:
        from phenotypic.sdk_ import (
            deliverables_dir,
            logs_dir,
            qc_dir,
            results_dir,
            slurm_scripts_dir,
        )

        out = Path("/tmp/run")
        assert deliverables_dir(out) == out / "deliverables"
        assert results_dir(out) == out / "results"
        assert qc_dir(out) == out / "deliverables" / "qc"
        assert logs_dir(out) == out / ".phenotypic" / "logs"
        assert slurm_scripts_dir(out) == out / ".phenotypic" / "slurm_scripts"


class TestBackCompatResolvers:
    def test_resolver_prefers_new_then_legacy_then_new_default(self, tmp_path: Path) -> None:
        from phenotypic.sdk_ import (
            processing_state_path,
            progress_dir,
            resolve_manifest_json_path,
            resolve_processing_state_path,
            resolve_progress_dir,
        )

        out = tmp_path
        # Neither exists -> default to new location
        assert resolve_processing_state_path(out) == processing_state_path(out)
        assert resolve_progress_dir(out) == progress_dir(out)
        # Legacy exists, new does not -> resolver returns legacy
        legacy_state = out / "processing_state.json"
        legacy_state.write_text("{}", encoding="utf-8")
        (out / "progress").mkdir()
        assert resolve_processing_state_path(out) == legacy_state
        assert resolve_progress_dir(out) == out / "progress"
        assert resolve_manifest_json_path(out) == out / "progress" / "manifest.json"
        # New exists -> new wins over legacy
        processing_state_path(out).parent.mkdir(parents=True, exist_ok=True)
        processing_state_path(out).write_text("{}", encoding="utf-8")
        progress_dir(out).mkdir(parents=True, exist_ok=True)
        assert resolve_processing_state_path(out) == processing_state_path(out)
        assert resolve_progress_dir(out) == progress_dir(out)


class TestMigrateLegacyMachineState:
    def test_moves_legacy_into_cache_dir(self, tmp_path: Path) -> None:
        from phenotypic.sdk_ import migrate_legacy_machine_state

        out = tmp_path
        (out / "progress").mkdir()
        (out / "progress" / "manifest.json").write_text("{}", encoding="utf-8")
        (out / "processing_state.json").write_text("{}", encoding="utf-8")
        (out / "processing_events.log").write_text("x\n", encoding="utf-8")
        moved = migrate_legacy_machine_state(out)
        assert moved is True
        assert (out / ".phenotypic" / "progress" / "manifest.json").is_file()
        assert (out / ".phenotypic" / "processing_state.json").is_file()
        assert (out / ".phenotypic" / "processing_events.log").is_file()
        assert not (out / "progress").exists()
        assert not (out / "processing_state.json").exists()

    def test_noop_when_already_migrated(self, tmp_path: Path) -> None:
        from phenotypic.sdk_ import migrate_legacy_machine_state, progress_dir

        out = tmp_path
        progress_dir(out).mkdir(parents=True)
        assert migrate_legacy_machine_state(out) is False

    def test_noop_when_nothing_present(self, tmp_path: Path) -> None:
        from phenotypic.sdk_ import migrate_legacy_machine_state

        assert migrate_legacy_machine_state(tmp_path) is False

    def test_completes_interrupted_partial_migration(self, tmp_path: Path) -> None:
        """A migration interrupted mid-move (``.phenotypic/`` exists with only
        some artifacts inside, the rest still at the root) completes on the next
        call instead of being skipped — guards against split state after a
        SLURM preemption."""
        from phenotypic.sdk_ import (
            migrate_legacy_machine_state,
            progress_dir,
            processing_state_path,
            event_log_path,
        )

        out = tmp_path
        # progress/ already moved; state + events still at the legacy root.
        progress_dir(out).mkdir(parents=True)
        (out / "processing_state.json").write_text("{}", encoding="utf-8")
        (out / "processing_events.log").write_text("x\n", encoding="utf-8")
        assert migrate_legacy_machine_state(out) is True
        assert processing_state_path(out).is_file()
        assert event_log_path(out).is_file()
        assert not (out / "processing_state.json").exists()
        assert not (out / "processing_events.log").exists()

    def test_partial_present_moves_only_what_exists(self, tmp_path: Path) -> None:
        """Only the legacy artifacts that exist are moved (e.g. an event log but
        no state file), and a re-run is then a no-op."""
        from phenotypic.sdk_ import migrate_legacy_machine_state, event_log_path

        out = tmp_path
        (out / "processing_events.log").write_text("x\n", encoding="utf-8")
        assert migrate_legacy_machine_state(out) is True
        assert event_log_path(out).is_file()
        assert not (out / "processing_events.log").exists()
        assert migrate_legacy_machine_state(out) is False


class TestClearMachineState:
    def test_removes_phenotypic_cache_and_preserves_outputs(
        self, tmp_path: Path
    ) -> None:
        """``--restart`` wipes ALL machine-state (state + event log + progress)
        but leaves user-facing output artifacts (``results/``, ``deliverables/``)
        intact — restart re-runs the orchestration without nuking outputs."""
        from phenotypic.sdk_ import (
            clear_machine_state,
            deliverables_dir,
            event_log_path,
            logs_dir,
            phenotypic_cache_dir,
            processing_state_path,
            progress_dir,
            results_dir,
            slurm_scripts_dir,
        )

        out = tmp_path
        progress_dir(out).mkdir(parents=True)
        (progress_dir(out) / "manifest.json").write_text("{}", encoding="utf-8")
        processing_state_path(out).write_text("{}", encoding="utf-8")
        event_log_path(out).write_text("x\n", encoding="utf-8")
        logs_dir(out).mkdir(parents=True)
        (logs_dir(out) / "run.log").write_text("log\n", encoding="utf-8")
        slurm_scripts_dir(out).mkdir(parents=True)
        (slurm_scripts_dir(out) / "array.sh").write_text("#!/bin/bash\n", encoding="utf-8")
        deliverables_dir(out).mkdir(parents=True)
        (deliverables_dir(out) / "master_measurements.parquet").write_bytes(b"x")
        results_dir(out).mkdir(parents=True)
        (results_dir(out) / "keep.parquet").write_bytes(b"x")

        assert clear_machine_state(out) is True
        assert not phenotypic_cache_dir(out).exists()
        # User-facing outputs survive.
        assert (deliverables_dir(out) / "master_measurements.parquet").is_file()
        assert (results_dir(out) / "keep.parquet").is_file()

    def test_removes_legacy_root_machine_state(self, tmp_path: Path) -> None:
        """A pre-migration (legacy-layout) run being restarted has its root-level
        machine-state cleared too."""
        from phenotypic.sdk_ import clear_machine_state

        out = tmp_path
        (out / "progress").mkdir()
        (out / "progress" / "manifest.json").write_text("{}", encoding="utf-8")
        (out / "processing_state.json").write_text("{}", encoding="utf-8")
        (out / "processing_events.log").write_text("x\n", encoding="utf-8")
        assert clear_machine_state(out) is True
        assert not (out / "progress").exists()
        assert not (out / "processing_state.json").exists()
        assert not (out / "processing_events.log").exists()

    def test_restart_preserves_terminal_failure_journal(
        self, tmp_path: Path
    ) -> None:
        from phenotypic.sdk_ import (
            clear_machine_state,
            processing_state_path,
            terminal_failures_jsonl_path,
        )

        processing_state_path(tmp_path).parent.mkdir(parents=True)
        processing_state_path(tmp_path).write_text("{}", encoding="utf-8")
        journal = terminal_failures_jsonl_path(tmp_path)
        journal.write_text('{"work_id":"historical"}\n', encoding="utf-8")

        assert clear_machine_state(tmp_path) is True
        assert journal.read_text(encoding="utf-8") == (
            '{"work_id":"historical"}\n'
        )
        assert not processing_state_path(tmp_path).exists()

    def test_noop_when_nothing_present(self, tmp_path: Path) -> None:
        from phenotypic.sdk_ import clear_machine_state

        assert clear_machine_state(tmp_path) is False


# ---------------------------------------------------------------------------
# Grep gate: no hand-joined machine-state paths outside _io_constants
# ---------------------------------------------------------------------------


class TestNoHandJoinedStatePaths:
    def test_machine_state_paths_only_in_io_constants(self) -> None:
        """No module outside _io_constants (sweep excepted) hand-joins
        machine-state paths; everything must go through the helpers."""
        import subprocess

        pattern = (
            r'/ ?"progress"|/ ?PROCESSING_STATE_JSON|/ ?"processing_state\.json"'
            r'|/ ?PROCESSING_EVENTS_LOG|/ ?"processing_events\.log"|/ ?DIR_PROGRESS'
        )
        proc = subprocess.run(
            ["grep", "-rn", "--include=*.py", "-E", pattern, "src/phenotypic"],
            capture_output=True,
            text=True,
        )
        offenders = [
            ln
            for ln in proc.stdout.splitlines()
            if "_io_constants.py" not in ln
            and "/sweep/" not in ln  # D11: sweep intentionally excluded
            and "checkpoint_handler" not in ln  # progress_dir.parent / EVENTS — correct by design (D14)
        ]
        assert offenders == [], "Hand-joined machine-state paths remain:\n" + "\n".join(
            offenders
        )


# ---------------------------------------------------------------------------
# tools_ reporters resolve run state via the .phenotypic resolvers
# ---------------------------------------------------------------------------


class TestReporterReadsResolve:
    def test_generate_report_finds_state_in_phenotypic(self, tmp_path: Path) -> None:
        from phenotypic.sdk_ import event_log_path, processing_state_path

        processing_state_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
        processing_state_path(tmp_path).write_text(
            '{"version":"2","datasets":{}}', encoding="utf-8"
        )
        event_log_path(tmp_path).write_text("", encoding="utf-8")
        from phenotypic.sdk_.generate_report import _load_state_for_report

        state = _load_state_for_report(tmp_path)
        assert state is not None


# ---------------------------------------------------------------------------
# Process-only run keeps its pipeline.json under .phenotypic/ (no deliverables)
# ---------------------------------------------------------------------------


def test_phenotypic_cache_pipeline_json_path(tmp_path: Path) -> None:
    from phenotypic.sdk_ import PIPELINE_JSON, phenotypic_cache_pipeline_json_path

    assert (
        phenotypic_cache_pipeline_json_path(tmp_path)
        == tmp_path / ".phenotypic" / PIPELINE_JSON
    )


# ---------------------------------------------------------------------------
# Tune machine-state cache (.pht-tune-cache/) — the tune-run's hidden state root
# ---------------------------------------------------------------------------


class TestTuneCachePaths:
    """The ``.pht-tune-cache/`` family relocates the tune run's machine-state.

    Mirrors the forward run's ``.phenotypic/`` cache: ``study.db`` (+ WAL),
    the held-out ``split.json``, and the GUI-discovery ``run.json`` marker live
    under a hidden cache root so they don't clutter the user-facing output and
    survive a fresh ``deliverables/`` rewrite. ``trials.parquet`` deliberately
    stays at the output root (it is the user-facing journal + Optuna resume).
    """

    @pytest.fixture
    def output(self) -> Path:
        return Path("/tmp/pht_tune_run")

    def test_dir_pht_tune_cache_constant(self) -> None:
        from phenotypic.sdk_ import DIR_PHT_TUNE_CACHE

        assert DIR_PHT_TUNE_CACHE == ".pht-tune-cache"

    def test_run_marker_filename_constant(self) -> None:
        from phenotypic.sdk_ import RUN_MARKER_JSON

        assert RUN_MARKER_JSON == "run.json"

    def test_tune_cache_dir(self, output: Path) -> None:
        from phenotypic.sdk_ import tune_cache_dir

        assert tune_cache_dir(output) == output / ".pht-tune-cache"

    def test_tune_cache_run_marker_path(self, output: Path) -> None:
        from phenotypic.sdk_ import tune_cache_run_marker_path

        assert tune_cache_run_marker_path(output) == (
            output / ".pht-tune-cache" / "run.json"
        )

    def test_tune_cache_study_db_path(self, output: Path) -> None:
        from phenotypic.sdk_ import tune_cache_study_db_path
        from phenotypic.sdk_._io_constants import STUDY_DB

        assert tune_cache_study_db_path(output) == (
            output / ".pht-tune-cache" / STUDY_DB
        )

    def test_tune_cache_splits_dir(self, output: Path) -> None:
        from phenotypic.sdk_ import tune_cache_splits_dir
        from phenotypic.sdk_._io_constants import DIR_SPLITS

        assert tune_cache_splits_dir(output) == (
            output / ".pht-tune-cache" / DIR_SPLITS
        )

    def test_tune_cache_split_assignment_path(self, output: Path) -> None:
        from phenotypic.sdk_ import tune_cache_split_assignment_path
        from phenotypic.sdk_._io_constants import (
            DIR_SPLITS,
            SPLIT_ASSIGNMENT_JSON,
        )

        assert tune_cache_split_assignment_path(output) == (
            output / ".pht-tune-cache" / DIR_SPLITS / SPLIT_ASSIGNMENT_JSON
        )

    def test_trials_parquet_stays_at_output_root(self, output: Path) -> None:
        """The journal is user-facing + the Optuna resume source — NOT relocated."""
        from phenotypic.sdk_._io_constants import (
            TRIALS_PARQUET,
            trials_parquet_path,
        )

        assert trials_parquet_path(output) == output / TRIALS_PARQUET

    def test_resolve_study_db_prefers_cache_then_legacy(self, tmp_path: Path) -> None:
        """Read-fallback: cache location wins; a legacy-root study.db is found."""
        from phenotypic.sdk_ import (
            resolve_study_db_path,
            tune_cache_study_db_path,
        )
        from phenotypic.sdk_._io_constants import _legacy_study_db_path

        # Neither present → defaults to the new cache location.
        assert resolve_study_db_path(tmp_path) == tune_cache_study_db_path(tmp_path)
        # Only the legacy root copy present → resolver finds it (no migration).
        legacy = _legacy_study_db_path(tmp_path)
        legacy.write_bytes(b"sqlite")
        assert resolve_study_db_path(tmp_path) == legacy
        # Cache copy present → it wins over the legacy copy.
        cache = tune_cache_study_db_path(tmp_path)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(b"sqlite")
        assert resolve_study_db_path(tmp_path) == cache

    def test_resolve_split_prefers_cache_then_legacy(self, tmp_path: Path) -> None:
        """A missing split silently re-derives — so resume must find legacy-root."""
        from phenotypic.sdk_ import (
            resolve_split_assignment_path,
            tune_cache_split_assignment_path,
        )
        from phenotypic.sdk_._io_constants import _legacy_split_assignment_path

        assert resolve_split_assignment_path(tmp_path) == (
            tune_cache_split_assignment_path(tmp_path)
        )
        legacy = _legacy_split_assignment_path(tmp_path)
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.write_text("{}", encoding="utf-8")
        assert resolve_split_assignment_path(tmp_path) == legacy
        cache = tune_cache_split_assignment_path(tmp_path)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text("{}", encoding="utf-8")
        assert resolve_split_assignment_path(tmp_path) == cache


# ---------------------------------------------------------------------------
# Tune deliverable-path helpers + constants are re-exported at package level
# ---------------------------------------------------------------------------


class TestTuneReExports:
    """``from phenotypic.sdk_ import <tune helper>`` must NOT AttributeError.

    Several tune deliverable-path helpers + filename/dir constants live in
    ``_io_constants.py`` but were missing from the ``tools_/__init__`` re-export
    surface, so a GUI reader using the conventional ``from phenotypic.sdk_
    import …`` would crash. This guards the package-level re-export contract
    (and that each re-export is the SAME object as its ``_io_constants`` source).
    """

    _PATH_HELPERS = (
        "trials_parquet_path",
        "tuning_spec_path",
        "best_pipeline_path",
        "param_importance_path",
        "generalization_path",
        "pareto_dir",
        "pareto_front_parquet_path",
        "pareto_best_pipeline_path",
        "pareto_importance_path",
    )
    _CONSTANTS = (
        "STUDY_DB",
        "SPLIT_ASSIGNMENT_JSON",
        "TRIALS_PARQUET",
        "BEST_PIPELINE_JSON",
        "TUNING_SPEC_JSON",
        "PARAM_IMPORTANCE_JSON",
        "GENERALIZATION_JSON",
        "PARETO_FRONT_PARQUET",
        "RUN_MARKER_JSON",
        "DIR_SPLITS",
        "DIR_PARETO",
        "DIR_PHT_TUNE_CACHE",
    )

    def test_path_helpers_reexported_and_identical(self) -> None:
        import phenotypic.sdk_ as tools
        from phenotypic.sdk_ import _io_constants as io

        for name in self._PATH_HELPERS:
            assert hasattr(tools, name), f"{name} missing from tools_ re-exports"
            assert name in tools.__all__, f"{name} missing from tools_.__all__"
            assert getattr(tools, name) is getattr(io, name)

    def test_constants_reexported_and_identical(self) -> None:
        import phenotypic.sdk_ as tools
        from phenotypic.sdk_ import _io_constants as io

        for name in self._CONSTANTS:
            assert hasattr(tools, name), f"{name} missing from tools_ re-exports"
            assert name in tools.__all__, f"{name} missing from tools_.__all__"
            assert getattr(tools, name) == getattr(io, name)


# ---------------------------------------------------------------------------
# Task 2: qc_dir relocated under deliverables/
# (the `resolve_qc_dir` back-compat resolver was deleted in P6 Task 7 --
#  `BundleLayout.qc_dir` is the one with callers)
# ---------------------------------------------------------------------------


def test_qc_dir_is_now_under_deliverables(tmp_path: Path) -> None:
    from phenotypic.sdk_ import deliverables_dir, qc_dir

    assert qc_dir(tmp_path) == deliverables_dir(tmp_path) / "qc"




def test_bundle_layout_qc_dir_resolves_legacy(tmp_path: Path) -> None:
    import polars as pl

    from phenotypic.sdk_ import BundleLayout

    out = tmp_path / "run"
    (out / "deliverables").mkdir(parents=True)
    pl.DataFrame({"Metadata_Dataset": ["p1"]}).write_parquet(
        out / "deliverables" / "master_measurements.parquet"
    )
    (out / "qc").mkdir()  # legacy root qc, no deliverables/qc yet
    layout = BundleLayout.detect(out)
    assert layout.qc_dir == out / "qc"


# ---------------------------------------------------------------------------
# migrate_legacy_qc
# ---------------------------------------------------------------------------


def test_migrate_legacy_qc_moves_once(tmp_path: Path) -> None:
    from phenotypic.sdk_ import migrate_legacy_qc, qc_dir

    legacy = tmp_path / "qc"
    legacy.mkdir()
    (legacy / "curation_labels.parquet").write_bytes(b"x")
    (tmp_path / "deliverables").mkdir()

    assert migrate_legacy_qc(tmp_path) is True
    assert (qc_dir(tmp_path) / "curation_labels.parquet").is_file()
    assert not legacy.exists()
    # Idempotent: second call is a no-op.
    assert migrate_legacy_qc(tmp_path) is False


def test_migrate_legacy_qc_noop_when_no_legacy(tmp_path: Path) -> None:
    from phenotypic.sdk_ import migrate_legacy_qc

    (tmp_path / "deliverables").mkdir()
    assert migrate_legacy_qc(tmp_path) is False


def test_migrate_legacy_qc_noop_when_canonical_exists(tmp_path: Path) -> None:
    from phenotypic.sdk_ import migrate_legacy_qc, qc_dir

    (tmp_path / "qc").mkdir()
    (tmp_path / "qc" / "a.parquet").write_bytes(b"x")
    qc_dir(tmp_path).mkdir(parents=True)  # canonical already present
    assert migrate_legacy_qc(tmp_path) is False
    # Legacy is left untouched (no merge); resolver will still prefer canonical.
    assert (tmp_path / "qc" / "a.parquet").is_file()


def test_fingerprint_and_migration_paths_are_deterministic(
    tmp_path: Path,
) -> None:
    from phenotypic.sdk_ import (
        bytes_fingerprint,
        file_fingerprint,
        generation_staging_path,
        migration_backup_path,
        migration_lock_path,
        migration_receipt_path,
        paths_fingerprint,
        pipeline_publication_lock_path,
        source_cache_key,
    )

    config = tmp_path / "pipeline.pht-pipe.json"
    config.write_bytes(b'{"version":"1"}')
    fingerprint = file_fingerprint(config)

    assert fingerprint == bytes_fingerprint(config.read_bytes())
    snapshot = paths_fingerprint([config], root=tmp_path)
    config.write_bytes(b'{"version":"2"}')
    assert paths_fingerprint([config], root=tmp_path) != snapshot
    config.write_bytes(b'{"version":"1"}')
    assert source_cache_key(config, fingerprint) == source_cache_key(
        config, fingerprint
    )
    backup = migration_backup_path(
        config,
        timestamp="20260723T120000.000000Z",
        source_fingerprint=fingerprint,
    )
    receipt = migration_receipt_path(
        config,
        resulting_fingerprint=fingerprint,
    )
    assert backup.parent == receipt.parent == tmp_path / ".migration_backups"
    assert "20260723T120000.000000Z" in backup.name
    assert migration_lock_path(config) == (
        tmp_path / ".pipeline-config.migration.lock"
    )
    assert pipeline_publication_lock_path(config) == migration_lock_path(config)
    assert pipeline_publication_lock_path(tmp_path / "pipeline.json") == (
        migration_lock_path(config)
    )
    assert generation_staging_path(config, "generation-1").parent == tmp_path


def test_generation_staging_path_rejects_path_traversal(
    tmp_path: Path,
) -> None:
    from phenotypic.sdk_ import generation_staging_path

    with pytest.raises(ValueError):
        generation_staging_path(tmp_path / "target.json", "../escape")


def test_gui_log_constants_are_canonical_and_reexported() -> None:
    import phenotypic.sdk_ as sdk
    from phenotypic.sdk_ import _io_constants as io

    assert io.RUN_LOG_DIRNAME == ".gui_log"
    assert io.STDOUT_LOG == "stdout.log"
    assert io.GUI_LOG_FILENAMES == frozenset({"stdout.log"})
    assert sdk.RUN_LOG_DIRNAME == io.RUN_LOG_DIRNAME
    assert sdk.GUI_LOG_FILENAMES is io.GUI_LOG_FILENAMES


def test_generation_owner_and_completion_paths_use_progress_dir(
    tmp_path: Path,
) -> None:
    from phenotypic.sdk_ import (
        GUI_LAUNCH_OWNER_JSON,
        RUN_COMPLETION_JSON,
        gui_launch_owner_path,
        progress_dir,
        run_completion_marker_path,
    )

    assert gui_launch_owner_path(tmp_path) == (
        progress_dir(tmp_path) / GUI_LAUNCH_OWNER_JSON
    )
    assert run_completion_marker_path(tmp_path) == (
        progress_dir(tmp_path) / RUN_COMPLETION_JSON
    )


def test_zarr_store_path_is_the_only_suffix_joiner(tmp_path) -> None:
    from phenotypic.sdk_ import dataset_zarr_dir, zarr_store_path
    from phenotypic.sdk_.ngff_ import STORE_SUFFIX

    path = zarr_store_path(tmp_path, "plates", "plate_01")
    assert path == dataset_zarr_dir(tmp_path, "plates") / f"plate_01{STORE_SUFFIX}"
    assert path.parent.name == "zarr"


def test_dataset_zarr_dir_sits_beside_the_other_result_dirs(tmp_path) -> None:
    from phenotypic.sdk_ import dataset_results_dir, dataset_zarr_dir

    assert dataset_zarr_dir(tmp_path, "ds") == dataset_results_dir(tmp_path, "ds") / "zarr"


def test_store_stem_strips_the_whole_double_suffix(tmp_path) -> None:
    """``Path.stem`` leaves ``img.ome``; a wrong stem propagates silently."""
    from phenotypic.sdk_ import store_stem, zarr_store_path

    store = zarr_store_path(tmp_path, "ds", "img")
    assert store.stem == "img.ome"  # the trap this helper exists for
    assert store_stem(store) == "img"


def test_source_image_stem_normalizes_only_ome_zarr_sources() -> None:
    """A generic multi-dot file must keep pathlib's one-suffix behavior."""
    import phenotypic.sdk_ as sdk

    assert sdk.source_image_stem(Path("p01.ome.zarr")) == "p01"
    assert sdk.source_image_stem(Path("p01.channel.tiff")) == "p01.channel"
    assert sdk.source_image_stem(Path("p01.tiff")) == "p01"
    assert sdk.source_image_suffix(Path("p01.ome.zarr")) == ".ome.zarr"
    assert sdk.source_image_suffix(Path("p01.channel.tiff")) == ".tiff"


def test_store_revision_identity_changes_for_nested_member(tmp_path) -> None:
    from phenotypic.sdk_ import store_revision_identity

    store = tmp_path / "p01.ome.zarr"
    chunk = store / "rgb" / "c" / "0"
    chunk.parent.mkdir(parents=True)
    chunk.write_bytes(b"first")
    (store / "zarr.json").write_text("{}", encoding="utf-8")
    first = store_revision_identity(store)

    chunk.write_bytes(b"second-version")

    assert store_revision_identity(store) != first


def test_phenotypic_store_revision_uses_only_root_last_publication_token(
    tmp_path, monkeypatch
) -> None:
    """Published process stores must not recursively stat every chunk."""
    from phenotypic.sdk_ import _io_constants as io

    store = tmp_path / "plate.zarr"
    chunk = store / "rgb" / "0" / "c" / "0"
    chunk.parent.mkdir(parents=True)
    chunk.write_bytes(b"pixels")
    root = store / "zarr.json"
    root.write_text(
        '{"attributes":{"phenotypic":{'
        '"publication_protocol":"root-last-immutable-v1"}}}',
        encoding="utf-8",
    )

    monkeypatch.setattr(
        io,
        "_store_revision_snapshot",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("published store was recursively traversed")
        ),
    )

    first = io.store_revision_identity(store)
    chunk.write_bytes(b"different pixels")
    assert io.store_revision_identity(store) == first
    root.write_text(
        '{"attributes":{"phenotypic":{'
        '"publication_protocol":"root-last-immutable-v1","changed":true}}}',
        encoding="utf-8",
    )
    assert io.store_revision_identity(store) != first


def test_publication_token_detects_same_bytes_same_mtime_root_replacement(
    tmp_path,
) -> None:
    """Root identity closes the same-tick, byte-identical replacement gap."""
    from phenotypic.sdk_ import store_publication_token

    store = tmp_path / "plate.zarr"
    store.mkdir()
    root = store / "zarr.json"
    payload = (
        '{"attributes":{"phenotypic":{'
        '"publication_protocol":"root-last-immutable-v1"}}}'
    )
    root.write_text(payload, encoding="utf-8")
    initial_stat = root.stat()
    first = store_publication_token(store)
    replacement = store / "replacement.json"
    replacement.write_text(payload, encoding="utf-8")
    os.utime(
        replacement,
        ns=(initial_stat.st_atime_ns, initial_stat.st_mtime_ns),
    )
    replacement.replace(root)

    assert store_publication_token(store) != first


def test_phenotypic_named_block_without_publication_protocol_is_not_trusted(
    tmp_path,
) -> None:
    from phenotypic.sdk_ import store_publication_token

    store = tmp_path / "third-party.zarr"
    store.mkdir()
    (store / "zarr.json").write_text(
        '{"attributes":{"phenotypic":{"store_schema_version":3}}}',
        encoding="utf-8",
    )

    assert store_publication_token(store) is None


def test_store_revision_identity_rejects_nested_symlink(tmp_path) -> None:
    from phenotypic.sdk_ import store_revision_identity

    store = tmp_path / "p01.ome.zarr"
    store.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"secret")
    link = store / "chunk"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):  # pragma: no cover - platform guard
        pytest.skip("symlinks not supported on this platform/filesystem")

    with pytest.raises(OSError, match="symlink"):
        store_revision_identity(store)


def test_store_revision_identity_rejects_mutating_snapshot(
    tmp_path, monkeypatch
) -> None:
    from phenotypic.sdk_ import _io_constants as io

    store = tmp_path / "p01.ome.zarr"
    store.mkdir()
    chunk = store / "chunk"
    chunk.write_bytes(b"first")
    original = io._store_revision_snapshot
    calls = 0

    def mutating_snapshot(*args, **kwargs):
        nonlocal calls
        snapshot = original(*args, **kwargs)
        calls += 1
        if calls == 1:
            chunk.write_bytes(b"second-version")
        return snapshot

    monkeypatch.setattr(io, "_store_revision_snapshot", mutating_snapshot)

    with pytest.raises(OSError, match="changed during revision"):
        io.store_revision_identity(store)


def test_store_stem_round_trips_through_zarr_store_path(tmp_path) -> None:
    """The composition must be the identity, or resume reprocesses forever."""
    from phenotypic.sdk_ import store_stem, zarr_store_path

    for stem in ("img", "plate.01", "a.ome", "img.h5", "img.ome.zarr"):
        store = zarr_store_path(tmp_path, "ds", stem)
        assert store_stem(store) == stem
        assert zarr_store_path(tmp_path, "ds", store_stem(store)) == store


def test_store_stem_raises_on_a_path_that_is_not_a_store(tmp_path) -> None:
    """A silent ``.stem`` fallback is exactly the failure being prevented."""
    from phenotypic.sdk_ import store_stem

    with pytest.raises(ValueError, match="not an OME-Zarr store"):
        store_stem(tmp_path / "img.h5")
    with pytest.raises(ValueError, match="not an OME-Zarr store"):
        store_stem(tmp_path / "img.ome")


def test_plain_zarr_source_identity_strips_one_store_suffix(tmp_path) -> None:
    from phenotypic.sdk_ import (
        source_image_stem,
        source_image_suffix,
        store_stem,
    )

    store = tmp_path / "img.zarr"
    assert store_stem(store) == "img"
    assert source_image_stem(store) == "img"
    assert source_image_suffix(store) == ".zarr"


def test_dir_zarr_is_the_directory_name_zarr_store_path_uses(tmp_path) -> None:
    from phenotypic.sdk_ import DIR_ZARR, dataset_results_dir, dataset_zarr_dir

    assert DIR_ZARR == "zarr"
    assert dataset_zarr_dir(tmp_path, "ds") == (
        dataset_results_dir(tmp_path, "ds") / DIR_ZARR
    )


def _published_store(root: Path) -> Path:
    """Write the smallest store that declares the root-last publication."""
    store = root / "plate.zarr"
    store.mkdir()
    (store / "zarr.json").write_text(
        '{"attributes":{"phenotypic":{'
        '"publication_protocol":"root-last-immutable-v1"}}}',
        encoding="utf-8",
    )
    return store


def test_store_publication_token_takes_a_held_directory(tmp_path: Path) -> None:
    from phenotypic.sdk_ import _identity_io, store_publication_token

    store = _published_store(tmp_path)
    with _identity_io.open_identity_directory(store) as held:
        assert store_publication_token(store, root_directory=held) is not None


def test_the_revision_identity_matches_what_a_holder_measures(
    tmp_path: Path,
) -> None:
    """The comparison Browse actually makes, which the branch test missed.

    ``test_both_token_branches_agree_for_one_store`` below pins the two
    branches of one function. The route compares something else: a revision
    from ``store_revision_identity`` against a token the route computes while
    holding the store. Those were measured different ways, and on Windows a
    directory-entry query can report an older ``st_mtime_ns`` than an
    open-handle query for the same file -- so the route answered 409 "source
    image changed" for a store nobody had touched (run 35497611719, two tests).

    ``store_revision_identity`` now holds the store itself, so both sides
    measure through a handle and cannot drift apart.
    """
    from phenotypic.sdk_ import (
        _identity_io,
        store_publication_token,
        store_revision_identity,
    )

    store = _published_store(tmp_path)
    from_probe = store_revision_identity(store)
    with _identity_io.open_identity_directory(store) as held:
        from_route = store_publication_token(store, root_directory=held)

    assert from_probe == from_route


def test_a_refused_store_root_does_not_fall_back_to_a_path_measurement(
    tmp_path: Path,
) -> None:
    """A refusal is the contract firing, not an environment without a backend.

    ``published_token_through_a_hold`` falls back to the path measurement when
    the store cannot be held -- correct for "this platform has no backend", and
    a fail-open for "the hold rejected *this root*". ``IdentityRefused``
    subclasses ``ValueError``, so an ``except (OSError, ValueError)`` swallowed
    a refused root and then measured the very link the hold exists to reject,
    handing the caller a token for a store it had refused to open.
    """
    from phenotypic.sdk_._identity_io import IdentityRefused
    from phenotypic.sdk_._io_constants import published_token_through_a_hold

    (tmp_path / "real").mkdir()
    real = _published_store(tmp_path / "real")
    link = tmp_path / "link.zarr"
    try:
        link.symlink_to(real, target_is_directory=True)
    except (AttributeError, NotImplementedError, OSError):
        raise AssertionError(
            "this filesystem cannot create the symlink this guard needs; the "
            "check must fail rather than skip, or the fail-open goes unnoticed"
        ) from None

    with pytest.raises(IdentityRefused):
        published_token_through_a_hold(link)


def test_the_revision_identity_measures_through_a_hold_not_by_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Agreement cannot prove this off Windows, so pin the mechanism.

    ``test_the_revision_identity_matches_what_a_holder_measures`` above
    compares the two values -- but a path measurement and a handle measurement
    return the *same* digest on Linux and macOS. They diverge only on Windows,
    which no pull-request lane runs (``run-pytest-full.yml`` is
    ``schedule``/``workflow_dispatch``). So swapping the internal hold back to
    ``store_publication_token(store)`` leaves every value-comparing test green
    and silently restores the 409-forever bug exactly where CI cannot see it;
    that mutation was verified to survive. Assert the hold itself: the store
    root is opened by identity while the revision is measured.
    """
    from phenotypic.sdk_ import _identity_io, store_revision_identity

    if not _identity_io.identity_io_available():
        raise AssertionError(
            "identity-bound I/O must be available wherever this suite runs; "
            "without a backend this guard would pass without checking anything"
        )

    store = _published_store(tmp_path)
    held: list[Path] = []
    real_open = _identity_io.open_identity_directory

    def _spy(path, *args, **kwargs):
        held.append(Path(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(_identity_io, "open_identity_directory", _spy)

    revision = store_revision_identity(store)

    assert revision
    assert store in held, (
        "store_revision_identity measured the store without holding its root; "
        "the route compares against a held token and would 409 forever"
    )


def test_both_token_branches_agree_for_one_store(tmp_path: Path) -> None:
    """The path and held branches of one function measure the same token.

    Browse measures through a hold everywhere, but the path branch still
    answers wherever no identity backend exists and whenever the hold fails
    with an ordinary ``OSError`` (``published_token_through_a_hold``), so a
    token from either branch can meet one from the other. The digest folds
    ``st_mtime_ns``/``st_ctime_ns``/``st_ino``, so agreement is a property of
    both branches taking ``os.fstat`` of the open file -- not something either
    branch can be checked for alone. On Windows this failed while the path
    branch used ``os.lstat``, which reports a different ``st_ctime`` than
    ``os.fstat`` (python/cpython#157671).
    """
    from phenotypic.sdk_ import _identity_io, store_publication_token

    store = _published_store(tmp_path)
    by_path = store_publication_token(store)
    with _identity_io.open_identity_directory(store) as held:
        by_hold = store_publication_token(store, root_directory=held)
    assert by_path == by_hold is not None


def test_the_path_branch_measures_the_open_file_not_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A by-path stat that disagrees with the open file cannot move the token.

    Windows' ``os.lstat`` reports another ``st_ctime`` than ``os.fstat`` for
    the same file, and can report an older ``st_mtime_ns``. The agreement
    test above can only see that on Windows; this one simulates it anywhere
    by making ``Path.lstat`` of the store root disagree with the file.
    """
    import types

    from phenotypic.sdk_ import _identity_io, store_publication_token
    from phenotypic.sdk_.ngff_ import STORE_ROOT_JSON

    store = _published_store(tmp_path)
    root = store / STORE_ROOT_JSON
    real_lstat = Path.lstat

    def _skewed_lstat(self: Path) -> object:
        result = real_lstat(self)
        if self != root:
            return result
        return types.SimpleNamespace(
            st_mode=result.st_mode,
            st_size=result.st_size,
            st_mtime_ns=result.st_mtime_ns - 1_000,
            st_ctime_ns=result.st_ctime_ns - 7_000,
            st_ino=result.st_ino,
        )

    monkeypatch.setattr(Path, "lstat", _skewed_lstat)
    by_path = store_publication_token(store)
    with _identity_io.open_identity_directory(store) as held:
        by_hold = store_publication_token(store, root_directory=held)
    assert by_path == by_hold is not None


def test_a_hard_linked_root_yields_no_token_rather_than_raising(
    tmp_path: Path,
) -> None:
    """``IdentityRefused`` must not escape: it would turn a 404 into a 409.

    The held branch's backend refuses a multi-link member, where the function
    has always answered ``None`` ("use the conservative fallback").
    """
    from phenotypic.sdk_ import _identity_io, store_publication_token

    store = _published_store(tmp_path)
    try:
        os.link(store / "zarr.json", store / "zarr.json.link")
    except (AttributeError, NotImplementedError, OSError):
        pytest.skip("platform or filesystem does not support hard links")

    with _identity_io.open_identity_directory(store) as held:
        assert store_publication_token(store, root_directory=held) is None


def test_the_removed_posix_only_parameter_is_refused(tmp_path: Path) -> None:
    """The break is deliberate and must be visible, not silently ignored."""
    from phenotypic.sdk_ import store_publication_token

    with pytest.raises(TypeError):
        store_publication_token(tmp_path, root_dir_fd=3)


def test_old_typed_config_sibling():
    """Spec A4 / review M8: the pre-flip twin of a canonical typed name."""
    from pathlib import Path

    from phenotypic.sdk_ import old_typed_config_sibling

    assert old_typed_config_sibling(Path("d/best.pht-pipe.json")) == Path(
        "d/best.json.pht-pipe"
    )
    assert old_typed_config_sibling(Path("d/spec.pht-tune.json")) == Path(
        "d/spec.json.pht-tune"
    )
    assert old_typed_config_sibling(Path("d/pipeline.json")) is None
    assert old_typed_config_sibling(Path("d/pipeline.json.pht-pipe")) is None


@pytest.mark.parametrize(
    "name,expected",
    [
        # Every pipeline spelling: canonical, legacy typed, plain V1.
        ("p.pht-pipe.json", True),
        ("p.json.pht-pipe", True),
        ("pipeline.json", True),
        ("metrics.JSON", True),
        ("P.PHT-PIPE.JSON", True),
        ("P.JSON.PHT-PIPE", True),
        # Every non-pipeline typed suffix, canonical and legacy: each one ends
        # in ``.json`` (canonical) or is a typed config (legacy), and none is a
        # pipeline.
        ("x.pht-tune.json", False),
        ("x.json.pht-tune", False),
        ("x.pht-op.json", False),
        ("x.json.pht-op", False),
        ("x.pht-cc.json", False),
        ("x.json.pht-cc", False),
        ("P.PHT-TUNE.JSON", False),
        ("X.JSON.PHT-OP", False),
        ("X.PHT-CC.JSON", False),
        # Neither a pipeline suffix nor JSON.
        ("notes.txt", False),
        ("x.pht-pipe", False),
    ],
)
def test_is_pipeline_config_path(name: str, expected: bool) -> None:
    """A pipeline suffix that is no other typed config's suffix (spec PA6)."""
    from phenotypic.sdk_ import is_pipeline_config_path

    assert is_pipeline_config_path(name) is expected
    assert is_pipeline_config_path(Path("d") / name) is expected
