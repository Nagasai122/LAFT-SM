# P21 STATS_PLAN: pre-specified analysis

Written 2026-12-05, before any test of this plan was computed. At
this time P06, P06b, P06c, P07, P09, P10 and P19 are scored and their
descriptive tables exist; the exact McNemar tests of P07 (per seed,
uncorrected, against base cells) exist; P08, P11 and P12 are not
scored. The plan is pre-specified in that sense and no other; it is
not registered anywhere.

## 1. Primary contrasts (fixed list of the runbook)

| id | Contrast | Cell A | Cell B | Source of predictions |
|---|---|---|---|---|
| K1 | markers given no augmentation | `attn_m` | `attn` | P06 |
| K2 | markers given augmentation | `attn_m_aug` | `attn_aug` | P06 |
| K3 | augmentation given no markers | `attn_aug` | `attn` | P06 |
| K4 | augmentation given markers | `attn_m_aug` | `attn_m` | P06 |
| K5 | full model against markers alone | `attn_m_aug` | `markers_lr` | P06, P09 |
| K6 | full model against CodeBERT | `attn_m_aug` | `codebert` | P06, P11 |
| K7 | full model against rule-disjoint markers | `attn_m_aug` | `attn_m_ruledisjoint_aug` | P06, P07 |

Protocol: LOAO, primary labelling. Families: the five technique
folds (Union-Based, Time-Based, Error-Based, Tautology,
Blind-Conditional). Seeds: CORE (42, 123, 456); a run of cell A is
paired with the run of cell B of the same seed and fold.
`markers_lr` has no random state: the same model is paired with each
seed of cell A.

## 2. Inference

1. Test: exact two-sided McNemar test (binomial on the discordant
   counts) on the per-query predictions at threshold 0.5 of the
   held-out malicious rows of a fold: one test per contrast, family
   and seed (7 x 5 x 3 = 105 tests).
2. Multiplicity: Holm correction within each seed across the 35 tests
   (contrast x family), level 0.05.
3. Rule of GATE 2 (B5): a per-family difference is called significant
   only if its test survives the Holm correction in each of the three
   CORE seeds and the sign of the difference in DR is the same in the
   three; otherwise the direction per seed and the number of seeds in
   which the test survives are reported, and the word "significant" is
   not used. Per-seed tests are never pooled, summed or averaged into
   one p-value.
4. A contrast as a whole (over families) receives no test. A macro
   difference is described (item 3.2) and is not called significant.
5. The Residual fold is tested in the same way and reported in a
   table of its own; it is outside the Holm family and outside every
   macro mean.

## 3. Descriptive quantities

1. Per cell, family and seed: DR with its count and Clopper-Pearson
   95% interval; FPR as a count of the 3608 benign test rows with its
   Clopper-Pearson interval. Intervals are per run; no interval is
   computed over rows pooled across seeds.
2. Macro DR difference per contrast and seed, with a bootstrap
   percentile interval (10,000 resamples of the held-out malicious
   rows within each fold, paired between the two cells, generator
   seed 20261205): descriptive only. It treats the fitted models as
   fixed and carries no retraining variance.
3. Mean and standard deviation across the CORE seeds of every
   per-family and macro value (three values; a rough spread, not an
   interval).
4. For GATE 3 (obligation of the GATE 2 rulings): the input-disjoint
   macro DR of every P06 cell with its per-family values; the tests
   of K1 and K2 under rule 2.3.

## 4. Secondary analyses (labelled as such wherever shown)

1. The 105 tests repeated on the input-disjoint subset of the
   held-out rows, same correction and rule.
2. Benign rows: exact McNemar per contrast, fold and seed on the 3608
   benign test rows (false positives). The benign rows are the same
   in every fold, hence the five folds are not independent readings;
   Holm within seed across the 35 tests is applied all the same and
   the dependence is stated.
3. P08: the 45 comparisons of the leave-one-marker-out cells and
   `attn_m5_aug` against `attn_m_aug`, as fixed in the P08 rationale
   (their own Holm family; computed in P08).
4. P12 b and c (generator labels): contrasts K1 to K6 with the cells
   trained on each Superviz25-SQL fold; exact McNemar on the held-out
   malicious rows per contrast, fold and seed; Holm within seed across
   contrast x fold, separately for b and for c; rule 2.3.
5. Holdout: no test. Holdout rows share inputs with training rows.

## 5. What will not be done

- No test on macro means; no t-test or Wilcoxon test over folds or
  seeds (five folds or three seeds are not a sample from which such a
  test has meaning here).
- No pooling of rows or p-values across seeds; no "significant in at
  least one seed".
- No one-sided test; no change of the level, of the family of the
  correction or of the list of contrasts after results are seen. A
  further comparison, if one is made, is labelled exploratory and
  left uncorrected-and-flagged or given its own stated correction.
- No effect is claimed from a non-significant result, and none is
  denied: counts and intervals are shown.

## 6. Wording

"Pre-specified", never "pre-registered". "Significant" only for a
difference that meets rule 2.3, with the test named. Flags of the
folds (designer-informed, augmentation-informed) accompany every
statement about an augmented cell.

## 7. Outputs

`stages/P21/tables/`: `tests_by_seed.csv` (one row per contrast,
family and seed: counts, discordant counts, exact p, Holm-adjusted p),
`rule_B5_by_contrast_family.csv`, `residual_tests.csv`,
`dr_intervals_by_run.csv`, `fpr_intervals_by_run.csv`,
`macro_bootstrap_by_seed.csv`, `input_disjoint_macro_by_cell.csv`,
`secondary_*.csv`.
