# Reference results

Files of the reported runs. They are read only: `laftsm ledger --compare` and `laftsm prepare` compare new outputs
with them, and no command writes here. `MANIFEST.md5` lists the md5 of every file in this folder.

| Path | Content |
|---|---|
| `ledger_<stage>.csv` | the results ledger of each stage: one row per metric key, with the value at full precision, the counts `k` and `n` where defined, the standard deviations across seeds and folds, the seeds and the md5 of the prediction files it was computed from |
| `prepared.md5` | md5 values of the artefacts built by `laftsm prepare` |
| `inputs/P04/` | the two tables of the fold-integrity trace (P04) that later stages read; the trace itself is not rerun |
| `protocol/STATS_PLAN.md` | the statistical plan, written before its tests were computed |
| `protocol/NAMES.yaml`, `protocol/NAMES_PROPOSED.yaml`, `protocol/NAMES_NEW_STAGES.yaml` | the vocabulary of the ledger keys: cells, protocols, scopes and conditions |

The protocol documents are kept verbatim, as written during the study, so that their md5 values match the
versions in force when the experiments were run. They refer to internal review steps, decisions and file paths of
the original working tree, which are not part of this repository.
