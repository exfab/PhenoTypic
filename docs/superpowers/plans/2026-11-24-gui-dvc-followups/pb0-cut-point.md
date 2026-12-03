# PB0 · PR B's cut point

**Spec:** §1 steps 4–5, D5, R13 (as amended in §12, "PR B plan review")

---

**Goal:** PR B starts from an `origin/main` that holds #281, #282 and PR A.

**Depends on:** **stop 2: #286 merged.** #282 is already on `main` (#287, `dab321874`), and
PR A took it by one merge commit (`91c7f70e3`). The waiter composition that spec §1 step 4
once gave to #282's rebase is PR A's merge, and its gate tests are in
`tests/unit/cli/test_cli_wait.py` on PR A (execution amendment, "PR A takes #282 by one merge
commit").

### Task 1: cut (orchestrator, no cluster)

- [ ] **Step 1: Confirm the base.** `gh pr view 286 --json state,mergeCommit` reads `MERGED`;
  `git fetch origin` and `git merge-base --is-ancestor <its merge commit> origin/main`.
- [ ] **Step 2: Cut** `feat/gui-stage4-measure` from `origin/main` in a new worktree
  `.claude/worktrees/gui-stage4`, then `uv sync --group dev --group test-qt --group docs
  --extra gui --extra napari --extra tune --extra topology`.
- [ ] **Step 3: Run** `$PT tests/unit/cli/test_cli_wait.py` on the cut (seconds). It must be
  green. A red test here is #286's regression, not PR B's work: stop and report.
- [ ] **Step 4: Anchors.** Every PR B `file:line` in PB1–PB4 was re-found by symbol name on
  the merged tree at `7d6c5aaa7` (PR A × `main`). Each cluster re-finds its own anchors by
  name when it starts; a moved line is not news, a **changed behaviour is stop 4**.
