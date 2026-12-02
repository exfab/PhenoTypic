"""The ``--mode measure`` table rewrite over per-pipeline run folders (#281 P3 Task 3).

``replace_image_tables`` picks its run folder by the measuring pipeline's
digest (spec D6): the same pipeline replaces its folder, keeping its number,
as new inodes; another pipeline adds a folder with the next number; every
other folder is carried byte for byte (D5). The rewrite writes no objmap, so
it leaves every embedding's ``stale`` flag as it found it (D7).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pyarrow.parquet as pq
import pytest

from phenotypic._cli._cli_failure_tracker import file_sha256
from phenotypic.sdk_ import list_table_runs, ngff_, replace_image_tables
from phenotypic.sdk_._file_locking import exclusive_path_lock
from phenotypic.sdk_._measurement_tables import StoreRootChangedError, _rewrite_store_tables
from tests._tiny_run import (
    objects_entry,
    other_tables,
    resave_with_objmap,
    tables_for_store,
    tree_digest,
)


@pytest.fixture
def SHA_B(pipeline_file_b) -> str:  # noqa: N802 - the plan's constant name
    """The digest of pipeline B, a pipeline other than the store's A."""
    return file_sha256(pipeline_file_b)


def _markers(run) -> set[str]:
    return set(pq.read_table(run.measurements_path())["Pipeline_Marker"].to_pylist())


def test_measure_with_a_new_pipeline_adds_a_folder(full_run_store, SHA_B):
    # Review Focus 3
    first = list_table_runs(full_run_store)[-1]
    before = tree_digest(full_run_store / "tables" / first.run_id)
    run = replace_image_tables(full_run_store, other_tables(full_run_store), pipeline_sha256=SHA_B)
    assert run.order == 2 and len(list_table_runs(full_run_store)) == 2
    assert tree_digest(full_run_store / "tables" / first.run_id) == before
    assert run.run_id == f"2-{SHA_B[:12]}" and run.pipeline_sha256 == SHA_B
    assert _markers(run) == {"other"} and _markers(first) == {"A"}


def test_measure_with_the_same_pipeline_twice_keeps_one_folder_and_its_rows(full_run_store):
    first = list_table_runs(full_run_store)[-1]
    rows = pq.read_table(first.measurements_path()).num_rows
    inode = first.measurements_path().stat().st_ino
    for _ in range(2):
        run = replace_image_tables(full_run_store, tables_for_store(full_run_store),
                                   pipeline_sha256=first.pipeline_sha256)
    assert run.run_id == first.run_id and len(list_table_runs(full_run_store)) == 1
    assert pq.read_table(run.measurements_path()).num_rows == rows
    # D6: the folder's files are rewritten as new inodes, never written through.
    assert run.measurements_path().stat().st_ino != inode


def test_the_measure_rewrite_leaves_stale_unchanged(store_with_crop_entry, SHA_B):
    # Built before the all-zeros resave: a store with no objects cannot be measured.
    tables = other_tables(store_with_crop_entry)
    resave_with_objmap(store_with_crop_entry, zeros=True)
    assert objects_entry(store_with_crop_entry)["stale"] is True
    carried = list_table_runs(store_with_crop_entry)[0]
    before = tree_digest(carried.folder)
    replace_image_tables(store_with_crop_entry, tables, pipeline_sha256=SHA_B)
    assert objects_entry(store_with_crop_entry)["stale"] is True     # D7: no objmap written
    assert tree_digest(carried.folder) == before


def test_the_returned_run_is_the_one_the_promoted_root_declares(full_run_store, SHA_B):
    # The per-image record declares this run's table (D6a), so it must be the
    # root's entry, not a description of an intended write.
    run = replace_image_tables(full_run_store, other_tables(full_run_store), pipeline_sha256=SHA_B)
    declared = next(
        (r for r in list_table_runs(full_run_store) if r.run_id == run.run_id), None
    )
    assert declared is not None and dict(declared.descriptor) == dict(run.descriptor)
    assert run.measurements_path().is_file()


def test_an_unknown_digest_replaces_the_highest_unknown_folder(full_run_store):
    first = list_table_runs(full_run_store)[-1]
    for _ in range(2):
        run = replace_image_tables(full_run_store, other_tables(full_run_store), pipeline_sha256=None)
    assert [r.run_id for r in list_table_runs(full_run_store)] == [first.run_id, "2-unknown"]
    assert run.run_id == "2-unknown" and run.pipeline_sha256 is None


@pytest.mark.parametrize("with_lifecycle_guard", [False, True])
def test_rewrite_preserves_a_writer_that_committed_during_flush(
    full_run_store, SHA_B, tmp_path, monkeypatch, with_lifecycle_guard
):
    store = full_run_store
    expected = file_sha256(store / ngff_.STORE_ROOT_JSON)
    flushing, resume = Event(), Event()

    def pause_flush(_part):
        flushing.set()
        assert resume.wait(timeout=10)

    def lifecycle_guard():
        return exclusive_path_lock(tmp_path / "lifecycle.lock")

    guard = lifecycle_guard if with_lifecycle_guard else None
    monkeypatch.setattr(ngff_, "fsync_tree", pause_flush)
    with ThreadPoolExecutor(max_workers=1) as executor:
        stale = executor.submit(
            _rewrite_store_tables,
            store,
            plan=lambda _block: lambda _part: None,
            durable=True,
            commit_guard=guard,
            clear_tables=False,
            expected_root_sha256=expected,
        )
        try:
            assert flushing.wait(timeout=10)
            winner = replace_image_tables(
                store, other_tables(store), pipeline_sha256=SHA_B, durable=False, commit_guard=guard
            )
            winner_digest = tree_digest(store)
        finally:
            resume.set()
        with pytest.raises(StoreRootChangedError):
            stale.result(timeout=10)

    assert tree_digest(store) == winner_digest
    assert _markers(winner) == {"other"}
    assert not list(store.parent.glob(f".{store.name}.*.part"))
