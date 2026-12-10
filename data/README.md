# Data

No third-party dataset is distributed with this repository. The raw files are placed in `data/raw/` (or the folder
named by `paths.raw_data` in `configs/local.yaml`). `laftsm prepare` checks the sha256 of every file before it builds
anything, and stops if a required file is missing or differs.

| File under `data/raw/` | Source | Licence as stated by the source | How to obtain |
|---|---|---|---|
| `Modified_SQL_Dataset.csv` | SQL Injection Dataset, https://www.kaggle.com/datasets/sajid576/sql-injection-dataset | listed as unknown on Kaggle | download by hand (Kaggle account) |
| `csic_database.csv` | CSIC 2010 HTTP dataset (Torrano-Giménez, Pérez-Villegas and Álvarez Marañón), Kaggle mirror https://www.kaggle.com/datasets/ispangler/csic-2010-web-application-attacks | not verified; check the Kaggle page before use | download by hand (Kaggle account) |
| `spider_train.parquet`, `spider_val.parquet` | Spider text-to-SQL benchmark (Yu et al., EMNLP 2018), https://huggingface.co/datasets/xlangai/spider | CC BY-SA 4.0 | `laftsm prepare --download` |
| `superviz25/dataset.csv` | Superviz25-SQL, version 2, https://doi.org/10.5281/zenodo.17086037 | MIT | `laftsm prepare --download` (about 1 GB) |

Two licences are unresolved. The Modified SQL Dataset states no licence, and the licence of the CSIC 2010 mirror
has not been verified. Their files are therefore not redistributed in any form, and users obtain them from the
sources under the sources' own terms.

Expected sha256 values:

```
60af1d160dcc5c3f61440dc8f0c019e8898243951e283402857c10294c6f5cc5  Modified_SQL_Dataset.csv
c420f0bc0464376de75b6c419a0ac226fe69fe12c8ac4908843273721e44e637  csic_database.csv
cb4b681558f6f8f428e516fb94c5a1cb19c5a0a0c153c0618c8cc4a28115d4cb  spider_train.parquet
c3e2a46303899a2d4afe3f6a3a62e59f8d589f241b3cbfb52356479b1f054888  spider_val.parquet
cd343652f37cd5d153a1cf417439e60c5e15f063642905b1d521cb5c5c96c4b5  superviz25/dataset.csv
```

## What each source is used for

- **Modified SQL Dataset**: the malicious payloads and one benign subset of the merged corpus.
- **Spider**: the second benign subset of the merged corpus (human-written SQL statements, labelled benign).
- **CSIC 2010**: the domain-shift evaluation, residual context fusion and continual learning
  (`domain_shift`, `context_fusion`, `continual`).
- **Superviz25-SQL**: the transfer experiments and the Holdout projections (`superviz_transfer`,
  `geometry.run_holdout`). Without it, `laftsm prepare` completes and these operations report the file as missing.

## What `laftsm prepare` builds

Under the output root (`outputs/` unless configured otherwise), in this order:

1. `data/Modified_SQL_Merged.csv`: the Modified SQL Dataset and the Spider queries, with the columns `query`,
   `label` and `benign_source`;
2. the corpus index, the evaluation masks and the corpus tables of the original family labelling (`stages/P01`);
3. the corrected family labelling: its corpus index and evaluation mask (`data/labelling_corrected`), the family
   of every row under both labellings and the corpus tables under the corrected labelling (`stages/P03`).

The md5 values of 27 of these artefacts in the reported runs are listed in `results/reference/prepared.md5`.
`laftsm prepare` compares the rebuilt files with them, and stops if one differs under the reported configuration.

## Files in this folder

- `processed/superviz_partition_rows.json`: the Superviz25-SQL row numbers of the adaptation, validation and held-out
  partitions (seed 42), with the preprocessing that defines the row numbering. It holds row numbers only, no
  dataset text.

The out-of-taxonomy items (`src/laftsm/data/oot_items.py`) were written for this study and are part of the code.
