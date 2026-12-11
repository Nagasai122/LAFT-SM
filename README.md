# LAFT-SM

LAFT-SM (Lightweight Attentive FastText with Structural Markers) detects SQL injection in query strings. It combines
SQL-aware FastText embeddings, masked softmax attention pooling and eight binary markers computed from the raw
query (six structural markers and two lexical markers), followed by a small multilayer perceptron. A three-way escalation gate passes uncertain or
out-of-distribution queries to a fine-tuned transformer.

This repository holds the code, the configuration and the reference results of the paper *LAFT-SM: Beyond Lexical
Memorisation: Family-Agnostic Structural Markers for Zero-Day SQL Injection Detection at Sub-Millisecond CPU
Latency* (N. S. Dasari and A. Badii). It rebuilds the corpus from the public sources, trains the models and recomputes
the results ledger behind the reported numbers, apart from the parts of the study that are not distributed: the
adversarial evaluation and the family annotation. `REPRODUCIBILITY.md` lists those parts and states which commands
have been verified.

## Installation

Python 3.12 is required. The reported models were trained on a CUDA 12.8 GPU. Analysis, inference and the classical
baselines run on a CPU.

`laftsm` reads the scientific configuration (`configs/`), the reference results (`results/reference/`) and the
processed data files (`data/processed/`) from the source tree; they are not part of the package. Every command except
`laftsm list` and `laftsm --version` needs the source tree: a clone installed in editable mode, or the clone or
extracted source archive named by `LAFTSM_HOME` for an installed wheel. The commands refuse to run without it.

```bash
git clone https://github.com/Nagasai122/LAFT-SM && cd LAFT-SM
python -m venv .venv
source .venv/bin/activate                              # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements/research-lock-cu128.txt    # environment of the reported runs (CUDA 12.8 wheels)
pip install -r requirements/release-additions.txt      # packages added by this release
pip install -e ".[test,baselines]"
pytest
```

| File | Environment |
|---|---|
| `requirements/research-lock-cu128.txt` | the reported runs (CUDA 12.8 build of PyTorch), kept as it was |
| `requirements/research-lock-cpu.txt` | the same pins with the CPU build of the same PyTorch release, for machines without a CUDA GPU |
| `requirements/release-additions.txt` | what this release adds: `skops`, which stores the classical checkpoints written by this release, and its two dependencies |
| `requirements/linux-constraints.txt` | the Linux packages that PyTorch and `huggingface-hub` install and the locks (written on Windows) leave open; add `-c requirements/linux-constraints.txt` on Linux |

`pip install -e .` alone installs the package with lower-bound dependencies instead. The extra `baselines` adds
`libinjection-python`, which is licensed GPLv3+ (see `THIRD_PARTY_NOTICES.md`) and is needed only by the libinjection
baseline; on Linux it is compiled from source and needs a C compiler. Without the raw data, 13 tests are skipped.

### Containers

`Dockerfile` builds two images: `cpu` (CPU lock) and `cuda` (the lock of the reported runs; the NVIDIA Container
Toolkit is needed to run it). Each holds the package, the configuration, the reference results and the processed data
files, and runs as a non-root user. Raw data, every generated output and the pretrained-model cache are mounted
(`compose.yaml`); no data or model is part of an image, and no image is published.

```bash
mkdir -p data/raw outputs                               # the raw files go in data/raw (see Data)
export LAFTSM_UID=$(id -u) LAFTSM_GID=$(id -g)          # Linux: outputs then belong to the host user
docker compose build cpu                                # or cuda
docker compose run --rm cpu prepare --download --pretrained
docker compose run --rm cpu analyse labelling
docker compose run --rm cuda run loao_factorial
```

| Mount | Content |
|---|---|
| `data/raw` (`LAFTSM_RAW`) → `/opt/laftsm/data/raw` | the raw files; written only by `prepare --download` |
| `outputs` (`LAFTSM_OUTPUTS`) → `/outputs` | prepared data, checkpoints, predictions, tables and run records |
| volume `hf-cache` → `/cache/huggingface` | CodeBERT and MiniLM at their recorded revisions |

The output folder must exist and be writable by the container user before the first run; a folder that Docker
creates for a missing path belongs to root, and the commands then fail with a permission error. The images leave out
`libinjection-python`; `docker compose build --build-arg WITH_LIBINJECTION=1 cpu` adds it. The OWASP CRS baseline
(`baselines.run_crs`) starts the pinned CRS container itself and runs on the host only: the images contain no Docker
client and are not given the host's Docker socket. Every other experiment runs in the containers.

### Platforms

| Platform | Status |
|---|---|
| Windows 11, x86-64, native | the platform of the reported runs; installation, tests, data preparation, analyses, ledger, inference and the retraining of one unit verified |
| Linux, x86-64, in the `cpu` and `cuda` images | installation, tests, data preparation, analyses, ledger and inference of archived checkpoints verified; a unit retrained in the `cuda` image differs from the reported one |
| Linux, native installation | not tested |
| macOS, ARM processors, GPUs other than the one of the reported runs | not tested |

`REPRODUCIBILITY.md` gives the outcome of each check, the measured sizes, times and memory, and the limits of
retraining on another platform.

## Data

No dataset is distributed with this repository. `data/README.md` lists the four sources, their licences, how to
obtain each file and the sha256 that `laftsm prepare` checks.

## Command-line interface

| Command | Purpose |
|---|---|
| `laftsm list [--order]` | experiments, their operations, tags, dependencies and the parts that are not run here |
| `laftsm prepare [--download] [--pretrained]` | check the raw files, build the merged corpus, the corpus index, the evaluation masks and the corrected labelling |
| `laftsm run <experiment or operation> ... [--device cpu\|cuda] [--seeds S] [--cells C]` | training and inference, with the invocations of the scientific configuration; the options replace the device, seeds or cells of every invocation |
| `laftsm analyse <experiment or operation> ...` | tables from existing outputs; no training |
| `laftsm ledger [--compare]` | recompute the results ledger; `--compare` checks it against `results/reference` |
| `laftsm all [--device cpu\|cuda]` | check the prerequisites of every operation, then run all of them in dependency order and compare the ledger |

### Preparing the data

1. Download `Modified_SQL_Dataset.csv` and `csic_database.csv` from Kaggle (an account is required; links in
   `data/README.md`) and place them in `data/raw/`. `laftsm prepare` requires `Modified_SQL_Dataset.csv`;
   `csic_database.csv` is needed only by the CSIC 2010 operations, which `laftsm prepare` names when it is absent.
2. Run `laftsm prepare --download --pretrained`. `--download` fetches the two Spider files and Superviz25-SQL (about
   1 GB) from their recorded links. `--pretrained` fetches CodeBERT and MiniLM at their recorded revisions into the
   local Hugging Face cache; the models are always loaded at these revisions, whatever the cache's `main` reference
   points to. Both options are needed only by the experiments that use these inputs (`laftsm list`
   shows the needs of each operation).
3. `laftsm prepare` checks the sha256 of every raw file, builds the merged corpus, the corpus index, the evaluation
   masks and the corrected labelling, and compares 27 of these artefacts with those of the reported runs. Written on
   another platform, an artefact can differ in bytes and still be equal in content. The comparison admits two such
   differences and no other: the row terminator of a CSV file (CRLF or LF, outside quoted fields) and the width of
   an integer column of a parquet file (int32 or int64). Every other byte of a CSV file, and the shape, columns,
   index, dtypes, values and missing values of a parquet file, must be equal. It reports how many artefacts were
   compared by content.

### Running one experiment

```bash
laftsm list                      # experiments, their operations, needs and the steps they run after
laftsm run loao_factorial        # training of every configured unit, on CUDA as configured
laftsm analyse loao_factorial    # tables; they are written to <output root>/stages/<stage>/tables/
```

`loao_factorial` needs only the prepared data, and `laftsm analyse labelling` needs nothing else either. Other
experiments read outputs of earlier ones (the `after:` column of `laftsm list`); the commands refuse to start until
those steps have completed in the same output root. The ledger comparison covers every supported experiment, so it is
not available after a single experiment.

### Running the complete workflow

The complete workflow needs:
- the four raw files and Superviz25-SQL;
- the two pretrained models;
- Docker with the pinned OWASP CRS image, so `laftsm all` runs on the host and not in the containers;
- the extra `baselines`;
- a CUDA device for the reported configuration.

```bash
laftsm all                       # prepare, every run operation and analysis, the ledger and its comparison
laftsm ledger --compare          # repeats the comparison
```

`laftsm all` checks the prerequisites of every run operation before it starts. Under the reported configuration, the
comparison exits 1 on any changed, missing or unreported key.

### Outputs, records and reuse

- `laftsm prepare` and every completed run operation leave a record in `<output root>/runs/`, with the size and md5
  of every output file, the environment variables given to its worker processes and the settings of the command's
  own process. Each trained model's `meta.json` records the settings of the worker that trained it.
- Running an operation again with the same code and configuration reuses its outputs after their md5 values have been
  recomputed and found unchanged.
- Before a run, an analysis or the ledger uses outputs of an earlier step, the commands check that the step has a
  record and that its outputs are unchanged.
- They refuse outputs of other code or another configuration, outputs changed after their record was written, and
  outputs without a record, such as those of an interrupted run. Move such outputs and their record away to run the
  step again.

## Configuration

- `configs/reported.yaml`: the scientific configuration of the reported experiments (split, seeds, model,
  training, cells and the invocation of every run operation). It is validated against a schema when loaded.
- An alternative configuration is a modified copy of `configs/reported.yaml`, selected by setting `LAFTSM_CONFIG`
  to its path (absolute, or relative to the current folder). Runs with `--device`, `--seeds` or `--cells` are also an
  alternative configuration, and their records are marked as not the reported configuration.
- Each configuration needs its own output root: one set of scientific settings and one set of overrides. The commands
  refuse an output root that holds runs of another configuration.
- The ledger needs the complete reported grid of units: the seeds, cell sets, LOAO folds and run invocations of
  `configs/reported.yaml`, without `--seeds` or `--cells`. A configuration that changes the grid gives the tables of
  the analyses it can complete; `laftsm ledger` refuses it (exit 2).
- Under an alternative configuration with the reported grid, `laftsm ledger --compare` lists the values that differ
  from the reported ones and exits 0. A missing, unexpected or empty key, or an absent or malformed ledger file,
  makes it exit 1 under any configuration.
- `configs/local.example.yaml`: the locations of the raw data, the outputs and the reference results. Copy it to
  `configs/local.yaml`, or name the copy in `LAFTSM_LOCAL_CONFIG`. `LAFTSM_OUTPUT_ROOT` overrides the output root.
  The device is chosen by the configured invocations and `--device`.

The reported runs used the environment in `REPRODUCIBILITY.md` (thread counts, hash seed, cuBLAS workspace,
offline model cache). `laftsm` sets it for every process it starts; the training driver refuses to start without
it.

## Repository layout

| Path | Content |
|---|---|
| `src/laftsm/models/` | tokeniser, FastText embedder, attention pooling, markers, classifier, transformer and classical cells |
| `src/laftsm/training/` | training driver, trainer, Mixup, head fine-tuning, provenance records |
| `src/laftsm/data/`, `src/laftsm/labelling/` | corpus, splits, augmentation, CSIC 2010 and Superviz25-SQL loaders, the corrected family labeller, the out-of-taxonomy items |
| `src/laftsm/gate/` | escalation gate and out-of-distribution scores |
| `src/laftsm/experiments/` | one module per experiment, and the registry of operations |
| `src/laftsm/ledger/` | the results ledger and its comparison |
| `src/laftsm/compat/` | loader for the archived classical checkpoints of the reported runs; for those trusted files only (its md5 and allow-list checks do not make an untrusted pickle safe) |
| `configs/` | reported and local configuration |
| `results/reference/` | reported ledger, recorded inputs and the historical protocol documents of the study, kept verbatim (`results/reference/README.md`, `MANIFEST.md5`) |
| `results/tables/` | 22 summary tables of the reported runs, copied unchanged from the analysis outputs (`results/README.md`) |
| `tests/` | unit and integration tests |

## Citation and licence

Citation data are in `CITATION.cff`. The code is released under the MIT licence (`LICENSE`). Datasets, pretrained
models and external tools keep their own licences (`THIRD_PARTY_NOTICES.md`).
