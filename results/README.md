# Results

| Folder | Content |
|---|---|
| `tables/` | 22 summary tables of the reported runs, described below |
| `reference/` | the reported results ledger, recorded inputs and protocol documents, read by `laftsm ledger --compare` and `laftsm prepare` (`reference/README.md`) |

## Summary tables

Each file in `tables/` is a byte-for-byte copy of a table that an analysis operation wrote for the reported runs
(`<output root>/stages/<stage>/tables/<source file>`), renamed only. Values keep full precision; no value, column or
aggregation was changed. The tables hold cell identifiers, fold and condition names, counts and aggregate metrics.
They contain no query text, payloads, predictions, annotation records or dataset rows.

| File | Content | Stage and source file | Operation | Ledger check |
|---|---|---|---|---|
| `loao_macro_by_cell.csv` | LOAO macro and micro DR, FPR, AUC, DR at 1% FPR and ECE of every cell, both labellings | P06 `loao_macro_core_seeds.csv` | `loao_factorial.tables` | 624 equal |
| `loao_by_family.csv` | the same metrics for each held-out family, with fold sizes and the prespecified fold flags | P06 `loao_by_fold_core_seeds.csv` | `loao_factorial.tables` | 2,808 equal; 624 without key |
| `holdout_by_cell.csv` | Holdout DR, FNR, FPR, AUC, ECE, Brier score and DR at 1% FPR of every cell | P19 `holdout_core_seeds.csv` | `loao_factorial.holdout_tables` | 528 equal |
| `nested_configuration_selection.csv` | configuration selected inside each outer LOAO fold under four selection statistics | P06c `selection_by_outer_fold.csv` | `nested_selection.tables` | no ledger for P06c |
| `marker_leave_one_out.csv` | LOAO macro rates of each leave-one-marker-out cell and the five-marker cell, beside the full cell | P08 `macro_core_seeds.csv` | `marker_ablation.tables` | 72 equal; 72 without key |
| `prespecified_contrasts_rule_b5.csv` | the seven prespecified contrasts per family, with the decision of rule B5 of the statistical plan | P21 `rule_B5_by_contrast_family.csv` | `statistics.tables` | 35 of 35 decisions equal |
| `baseline_marker_only_models_loao.csv` | LOAO macro metrics of the marker-only models (logistic regression, MLP, gradient boosting) | P09 `loao_macro_core_seeds.csv` | `baselines.tables` | 144 equal |
| `baseline_tfidf_models_loao.csv` | LOAO macro metrics of the TF-IDF models | P10 `loao_macro_core_seeds.csv` | `baselines.tables` | 144 equal |
| `baseline_owasp_crs_loao.csv` | LOAO macro metrics of the OWASP Core Rule Set at paranoia levels 1 to 4 (deterministic, one run) | P10 `crs_loao_macro.csv` | `baselines.crs_tables` | 48 equal |
| `transformers_loao.csv` | LOAO macro metrics of fine-tuned CodeBERT and MiniLM | P11 `loao_macro_core_seeds.csv` | `transformers.tables` | 96 equal |
| `transformers_holdout.csv` | Holdout metrics of fine-tuned CodeBERT and MiniLM | P11 `holdout_core_seeds.csv` | `transformers.tables` | 104 equal |
| `superviz_transfer_adaptation.csv` | transfer to Superviz25-SQL without and with k-shot adaptation (k = 20 to 200) | P12 `a_core_seeds.csv` | `superviz_transfer.tables` | 354 equal |
| `superviz_leave_one_technique_out.csv` | Superviz25-SQL, macro over held-out injection techniques | P12 `b_macro_core_seeds.csv` | `superviz_transfer.tables` | 42 equal |
| `superviz_leave_one_tamper_out.csv` | Superviz25-SQL, macro over held-out tamper scripts | P12 `c_macro_core_seeds.csv` | `superviz_transfer.tables` | 42 equal |
| `out_of_taxonomy_detection.csv` | detections of the out-of-taxonomy payloads by subset and of the hard benign queries, per cell | P13 `oot_core_seeds.csv` | `out_of_taxonomy.tables` | 246 equal; 1,476 without key |
| `escalation_gate_loao.csv` | LOAO fast path, escalation gate and tiebreaker alone: DR, FPR, escalation rates and changed decisions | P14 `loao_macro_core_seeds.csv` | `escalation_gate.tables` | 72 equal; 88 without key |
| `escalation_gate_fold_matched_tiebreakers.csv` | the gate by trigger, uncertainty band and coverage, with fold-matched tiebreakers | P14b `macro_core_seeds.csv` | `escalation_gate.sensitivity_tables` | 144 equal, by construction |
| `csic_domain_shift.csv` | CSIC 2010 detection by rows and by distinct texts, Holdout and LOAO checkpoints | P16 `domain_shift_core_seeds.csv` | `domain_shift.tables` | 336 equal; 336 without key |
| `csic_domain_gate.csv` | acceptance and detection of the domain gate on the corpus test split and on CSIC 2010, per scorer | P16 `domain_gate_core_seeds.csv` | `domain_shift.tables` | 128 equal; 492 without key |
| `csic_context_fusion.csv` | residual context fusion on CSIC 2010 under two cross-validation schemes and two threshold rules | P16cf `cv_core_seeds.csv` | `context_fusion.tables` | 200 equal, by construction; 280 without key |
| `continual_learning.csv` | DR, FPR and forgetting per strategy and window, with the per-seed values | P17 `core_seeds.csv` | `continual.tables` | 750 equal, by construction |
| `latency_summary_measured_hardware.csv` | latency distribution per inference path and device, in milliseconds | P20 `latency_summary.csv` | `efficiency.tables` | 44 equal; 121 without key |

### Conventions

- Columns ending in `_mean` and `_sd` are the mean and the standard deviation (n − 1) across the three core seeds
  42, 123 and 456 (`n_seeds`); `continual_learning.csv` gives the per-seed values as well. Columns without either
  suffix are counts, sizes or single-run values.
- Cells are defined in `configs/reported.yaml`; their display names are in `reference/protocol/NAMES.yaml`
  (for example `attn_m_aug` is the reported LAFT-SM configuration).
- LOAO macro values average the five technique folds; the fall-through fold (`Residual` in the corrected
  labelling, `Obfuscated` in the original) enters only the columns marked `with_fallthrough`. A fold enters a macro value only with at least 20 malicious rows. `labelling` is
  `corrected` (the primary labelling) or `original`.
- The `flags` column of `loao_by_family.csv` holds the flags prespecified for the augmented cells. The file it
  names, `original_labelling_augmentation_flags.csv`, is written by `laftsm analyse loao_factorial` and is not
  included here.
- Every operation listed is tagged `prespecified` in the operation registry (`laftsm list`).

### Latency

`latency_summary_measured_hardware.csv` describes the machine of the reported runs (`REPRODUCIBILITY.md`): an Intel
Core Ultra 9 275HX with one thread for the `cpu` rows and an NVIDIA GeForce RTX 5090 Laptop GPU for the `cuda` rows.
Latencies on other hardware are expected to differ. `laftsm run efficiency` measures them again;
`laftsm analyse efficiency` rebuilds the table from recorded raw timings, which are not distributed.

### Provenance and checks

- **Regeneration.** Each source table was regenerated byte-identically by the listed operation of this code from
  the archived prediction files of the reported runs (check R1 in `REPRODUCIBILITY.md`). After the runs of an
  experiment, `laftsm analyse <experiment>` writes the table to
  `<output root>/stages/<stage>/tables/<source file>`, where it can be compared with the copy here.
- **Ledger check.** For each mapped table value, the ledger key it reports was constructed from the row (cell,
  labelling, fold or condition) and the column definition. The value was then compared with that key in
  `reference/ledger_<stage>.csv`: `_mean` with the key's value and `_sd` with its `sd_across_seeds`. A value was
  never matched by searching the ledger for an equal number. "Equal" counts the values that agree with their key
  (no value differs from its key). "Without key" counts the values of columns that the ledger does not record, such
  as counts, thresholds, quartiles, differences or acceptance by rows; these values rest on the regeneration check
  alone.
- **Independence.** The ledger keys of `escalation_gate_fold_matched_tiebreakers.csv`, `csic_context_fusion.csv`
  and `continual_learning.csv` are written from these same tables by `src/laftsm/ledger/new_stages.py`, so their
  agreement holds by construction and adds no independent evidence. The other ledgers are computed by separate
  code: from the prediction files, from the raw timings (P20), or from per-run tables of the same stage (P13).
- **Rule B5.** The 35 decisions in `prespecified_contrasts_rule_b5.csv` were compared with the keys
  `LOAO+vs-<cell_b>.rule-B5.<cell_a>.<family>.core` of `reference/ledger_P21.csv`. The ledger derives these
  decisions again from the per-seed tests of the same stage (`tests_by_seed.csv`), so the check confirms the
  application of the rule and shares its input tests with the table.

### Not included

Prediction files, checkpoints, dataset text and rows, the out-of-taxonomy items, annotation records, intermediate
per-seed and per-run tables, figures, and the adversarial evaluation (P15, P15b), which is private.

### Checksums

md5 of each file, equal to the md5 of its source table:

```
b6a22b71d32b5064f5a173e9838077b0 *tables/loao_macro_by_cell.csv
ed1ade134d030d3ca44006dae6825ac4 *tables/loao_by_family.csv
08bf456680cd0f7e341cbc1c23deb807 *tables/holdout_by_cell.csv
4a44b3b3bda07a2264825fec18beb630 *tables/nested_configuration_selection.csv
6ca4581d59ddfc5277ec67996b4302ff *tables/marker_leave_one_out.csv
9996a8366f88d0de0e70b08c0e65ee00 *tables/prespecified_contrasts_rule_b5.csv
bf63714977811bd75e101aff7349b29b *tables/baseline_marker_only_models_loao.csv
a0657420b92b8859a1409e3930fa8425 *tables/baseline_tfidf_models_loao.csv
320105d9059adc3b3255aa0952360f93 *tables/baseline_owasp_crs_loao.csv
7f5585d67fa3ca29506c9ed7911f2ceb *tables/transformers_loao.csv
6b303caf1190cc356bb3f851fb4e4ccc *tables/transformers_holdout.csv
4790dbcb0507553c42b14acdc54242c9 *tables/superviz_transfer_adaptation.csv
abd6a9fe3a9beca2dc098e8316c72e24 *tables/superviz_leave_one_technique_out.csv
40b83ac2c93a8ac492225e856ca4d4b1 *tables/superviz_leave_one_tamper_out.csv
d950bc4556976e1501e1425f953836c4 *tables/out_of_taxonomy_detection.csv
513d3fb3c5149b25866cbcd6985db3b9 *tables/escalation_gate_loao.csv
dea7c4c006155cc6fc6e102745144723 *tables/escalation_gate_fold_matched_tiebreakers.csv
7a412bc9d15702c187ff3b63e37a95fd *tables/csic_domain_shift.csv
0376ea68690ab96a07475250e8708b49 *tables/csic_domain_gate.csv
ace5ee17283e5203c0ef5e4f8b580a8e *tables/csic_context_fusion.csv
e35f49d3301bda3cd0fcd444e30dfaf7 *tables/continual_learning.csv
feee6664c1255c409965464b2a813d11 *tables/latency_summary_measured_hardware.csv
```
