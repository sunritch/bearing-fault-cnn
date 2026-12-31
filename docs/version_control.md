# Version control and artifact policy

The repository is a reproducible research project, not a storage location for
every execution. Keep source, inputs needed for reproduction, and reviewed
experimental evidence. Separate archived results from new local runs.

## Track

- All Python modules in `src/` (including the legacy baseline and
  preprocessing modules): they reproduce distinct experiments or are required
  by current verification and optimization code.
- `tests/`: optimization, local-output policy and report-figure reproduction tests using generated fixtures;
  no raw data or saved models are needed in Git.
- `README.md`, the English documentation, `.gitignore`, `.python-version`,
  and the three requirements files. The original requirements preserve the
  historical environment; the dedicated CPU requirements support reproduction.
- Official download manifest, verified-download hashes, preprocessing manifests,
  and the recorded verification and audit logs. Despite similar names, the
  historical prepared manifest and verified manifest describe different pipelines.
- Archived Phase 1 and Phase 2 results, including CSV/JSON metrics, configurations,
  reports, predictions and referenced figures. The audit reads archived results;
  do not discard them merely because they were generated.
- Formal Phase 3 archives (`opt_baseline`, `opt_mixed`, `opt_cross_load`):
  configuration, source manifest, split, checkpoint metadata, validation history,
  SVM selection, metrics and summary. Retain their existing protocol provenance
  and limitations; see [archived optimization runs](optimization.md#archived-optimization-runs).

## Keep local (do not track)

- Raw CWRU MAT files, prepared NPZ files and generated dataset directories.
- CNN/SVM weights and serialized estimators (`.pt`, `.pth`, `.joblib`, `.pkl`,
  `.onnx`, etc.). Generate these from the documented inputs. Load only trusted
  local serialized files.
- Virtual environments, bytecode, caches, IDE settings, environment secrets,
  temporary logs, patches and archives.
- Smoke checks, one-epoch trials, incomplete experiments, routine reruns and
  unreviewed output. Use `results/local/` for new experiments and
  `prepared_reproduce/` for legacy preprocessing.
- Personal/local path settings and duplicate scratch copies of outputs.

The previous `results/opt_v2_smoke/` archive is a one-epoch execution check,
not a research benchmark. It should be untracked, not used in the report.
The ignore rule covers this directory. To stop tracking an existing copy
without deleting the working files, use
`git rm -r --cached results/opt_v2_smoke` and review the staged deletion.
Git history is not rewritten.

## Review and promote a formal experiment

1. Run in a new directory under `results/local/` with the intended environment.
2. Check configuration, source hashes, disjoint splits, validation-selection
   metadata, complete metrics and summary. Record the source commit and runtime.
3. Keep only the relevant metadata, CSV/JSON, report and selected figures in a
   uniquely named formal archive outside `results/local/`. Do not copy weights,
   raw data or incomplete runs. Never overwrite an existing historical result.
4. Review `git status --short`, `git diff --stat` and `git diff --cached --stat`
   before committing explicitly selected files. Check ignored paths with
   `git check-ignore -v PATH`.

Ignore rules do not retroactively untrack files. When a local-only file is
already tracked, `git rm --cached PATH` removes it from the index while keeping
the working copy; review the staged changes before committing. No history
rewrite or force push is required.
