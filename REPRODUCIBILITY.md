# Reproducibility

This document states the environment of the reported runs, how the experiments map to the stage identifiers of
the reported results, what was verified about this code against the code that produced those results, and the
limits of that verification.

## Environment of the reported runs

| Item | Value |
|---|---|
| CPU | Intel Core Ultra 9 275HX (24 cores) |
| GPU | NVIDIA GeForce RTX 5090 Laptop GPU, driver 621.47 |
| Operating system | Windows 11 (build 26200) |
| Python | 3.12.7 |
| PyTorch | 2.11.0+cu128 (CUDA 12.8, cuDNN 91900) |
| Other packages | `requirements/research-lock-cu128.txt` |

Training and inference require these environment variables, set before Python starts. The training driver refuses
to start without them, and records them in every `meta.json`:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

Neural models were trained on the GPU with deterministic algorithms enabled. Latencies (`efficiency`) are
measurements on the CPU above with one thread, and are expected to differ on other machines.

## Experiments and stage identifiers

Output folders and ledger keys carry the stage identifiers of the reported runs (`P06`, `P11`, …).
`laftsm list` prints every operation with its tag, its dependencies and its prerequisites.

| Experiment | Stages | Question | Prerequisites beyond the corpus |
|---|---|---|---|
| `loao_factorial` | P06, P06b, P19 | Effects of markers, augmentation, pooling and Mixup under LOAO and Holdout; obfuscation hold-out | - |
| `nested_selection` | P06c | Selection of the configuration inside each outer LOAO fold | - |
| `rule_disjoint` | P07 | Markers that share a rule with the held-out family removed in training and test | - |
| `marker_ablation` | P08 | Leave-one-marker-out cells and the five-marker cell | - |
| `capacity_sensitivity` | P08b | Dropout and hidden-width variants of the reported cell | - |
| `baselines` | P09, P10, P10crs | Marker-only models, TF-IDF models, libinjection, the labelling rules and the OWASP Core Rule Set | Docker; `laftsm[baselines]` |
| `transformers` | P11 | Fine-tuned CodeBERT and MiniLM | pretrained models |
| `superviz_transfer` | P12, P12a, P12b, P12c | Transfer to Superviz25-SQL; leave-one-technique-out and leave-one-tamper-out | pretrained models; Superviz25-SQL |
| `out_of_taxonomy` | P13 | The hand-written out-of-taxonomy payloads and hard benign queries | pretrained models; `laftsm[baselines]` |
| `escalation_gate` | P14, P14b | The three-way escalation gate and its fold-matched tiebreakers | - |
| `domain_shift` | P16 | CSIC 2010 domain shift and the Mahalanobis domain gate | CSIC 2010 |
| `context_fusion` | P16cf | Residual context fusion of HTTP context on CSIC 2010 | CSIC 2010 |
| `continual` | P17 | Continual learning over a window schedule | CSIC 2010 |
| `geometry` | P18, P18b | Latent geometry within folds; Holdout projections and cluster metrics | Superviz25-SQL (P18b) |
| `efficiency` | P20 | Latency of the fast path, the gate and the tiebreakers | pretrained models |
| `statistics` | P21, P99 | The prespecified statistical plan and post-hoc transformer comparisons | - |
| `labelling` | P03 | Limits of the corrected labelling | - |

Every operation is tagged `prespecified` (defined in the stage plan before the stage was run), `posthoc` (added after
results of the stage were read) or `mixed` (`laftsm list` then tags each table). The statistical plan and the
vocabulary of the ledger keys are in `results/reference/protocol`. These are historical records of the study, kept
verbatim with their md5 values; they document how the reported results were defined and are not instructions for
this software.

Parts of the study that this repository does not run:

- the adversarial evaluation (P15, P15b), which is private. Its ledger values are not part of `results/reference`;
- the family annotation and the labelling decision (P02, P03 decision), which depend on annotation records. The
  corrected labeller that resulted from them is part of the code (`src/laftsm/labelling/corrected_labeller.py`);
- the fold-integrity trace (P04), whose two tables used by later stages are recorded inputs
  (`results/reference/inputs/P04`);
- the timing probe (P05), which planned the compute budget and feeds no reported value.

## Alternative configurations

The reported configuration is `configs/reported.yaml`, run without `--device`, `--seeds` or `--cells`.

An alternative is a modified copy named in `LAFTSM_CONFIG`, or a run with any of these overrides.
- An output root holds one configuration: one set of scientific settings and one set of overrides. The commands
  refuse to mix two configurations in one output root, so an alternative needs its own (`LAFTSM_OUTPUT_ROOT`).
- Every run record states whether it belongs to the reported configuration.
- Under an alternative configuration, `laftsm prepare` does not stop when a rebuilt artefact differs from
  `results/reference/prepared.md5`.
- The ledger and the P06 and P19 tables need the complete reported grid of units (seeds, cell sets, LOAO folds and
  run invocations). `laftsm ledger` refuses a configuration or a run override (`--seeds`, `--cells`) that changes
  the grid (exit 2), and the P06 tables refuse prediction files that are missing from, or not part of, the declared
  grid. A configuration that changes settings within the grid (model, training, cell definitions) is compared in
  full.
- `laftsm ledger --compare` separates two kinds of difference. A structural difference (a reported key not
  recomputed, a recomputed key not reported, a key without a value where the reported ledger has one, a recomputed
  stage without a reported ledger, an absent ledger file or duplicate keys) marks an incomplete or malformed output
  and makes it exit 1 under any configuration. A changed value makes it exit 1 under the reported configuration;
  under an alternative configuration it is listed as the expected effect of the changed settings, with exit 0.

## Installation scope

The package reads `configs/`, `results/reference/` and `data/processed/` from the source tree: the checkout of an
editable installation (`pip install -e .`), or the clone or extracted source archive named by `LAFTSM_HOME`. An
installed wheel alone does not contain them; `laftsm list` and `laftsm --version` run without them, and every other
command refuses to run. The source archive holds the complete source tree, tests included, and no data.

`requirements/research-lock-cu128.txt` records the environment of the reported runs and is kept as it was.
`requirements/release-additions.txt` lists the packages this release adds: `skops`, which stores the classical
checkpoints written by this release (the reported runs stored joblib files), and its dependencies `prettytable` and
`wcwidth`. `requirements/research-lock-cpu.txt` repeats every pin of the research lock with the CPU build of the same
PyTorch release (2.11.0+cpu). `requirements/linux-constraints.txt` pins the 20 packages that PyTorch 2.11.0+cu128
and `huggingface-hub` install on Linux and the Windows lock leaves open (the CUDA runtime libraries, Triton and
`hf-xet`); they were resolved in the `python:3.12.7-slim-bookworm` image on 11 December 2026.

The container images (`Dockerfile`, `compose.yaml`) install these files on that image. The `cuda` image needs a
Linux host or WSL 2 with the NVIDIA Container Toolkit; the `cpu` image needs any Docker host. The OWASP CRS baseline
starts its own container through the host's Docker and is not run inside the images.

## Public reproduction

A user with the raw data can repeat:
- `laftsm prepare`, which compares 27 rebuilt artefacts with the md5 values of the reported runs;
- the tests;
- the training, analyses and ledger of the supported experiments, comparing the ledger with
  `results/reference` (`laftsm ledger --compare`).

Retrained neural models are expected to match the reported values only on hardware and software close to those
above (see Limitations).

## Verification of this code (private regression)

This code is a consolidation of the code that produced the reported results. The comparisons below used the
archived outputs of the reported runs, which are not distributed, so a user cannot repeat them. They were made on
10 December 2026 on the machine above; their reports are kept with the authors' records.

| Check | What was compared | Outcome |
|---|---|---|
| Data (L1) | the corpus, the corpus index, the evaluation masks, both labellings and 21 corpus tables, rebuilt from the four raw files by `laftsm prepare`, against the md5 values of the reported runs (`results/reference/prepared.md5`) | 27 of 27 equal |
| Analysis (R1) | every analysis operation and the ledger, run on the archived predictions, against the archived tables | all 40 steps succeed; 245 files byte-identical; 4 differ in recorded paths, environment counts or a planned removal of a legacy comparison, with every value otherwise equal |
| Ledger | `laftsm ledger --compare` against `results/reference` | every recomputed key equal to the reported value (largest difference 0); P20 timings are measured again and not compared |
| Inference (R2) | CPU probabilities of three archived checkpoints (P06 `attn_m_aug`, P11 MiniLM, P11 CodeBERT; seed 42; 10,612 validation and test rows each), original code against this code | bitwise identical; also bitwise identical with restricted checkpoint loading (`weights_only=True`) and with the pretrained models loaded at their recorded revisions |
| Inference (R2), classical | the 12 learned classical checkpoints of P09 and P10 and the two fixed cells (seed 42) | 14 of 14 bitwise identical to the archived probabilities |
| Training path (R3) | normalised syntax trees of the training modules against the original code | identical apart from removed unused functions, restricted checkpoint loading, the reuse and environment checks of the driver, and recorded moves |
| Training (CUDA) | one unit retrained: P06, Holdout, `attn_m_aug`, seed 42, on the GPU above | training and validation sets, FastText weights, epochs (23) and every tensor of the checkpoint identical; all 10,612 probabilities exactly equal to the archived ones |
| Separate installation, one unit | the release archive extracted into an empty folder and installed as documented in a new virtual environment, with checksum-verified copies of the raw files and an empty model cache; `laftsm prepare --pretrained`, then `laftsm run loao_factorial.run` under a copy of `configs/reported.yaml` whose `loao_factorial.run` invocation names only the unit above (CUDA); no file of the original research folder was opened | 27 of 27 prepared artefacts equal; the unit trained in 23 epochs; its prediction values and the 39 tensors of its checkpoint bitwise equal to the archived ones; the P06 ledger builder, run on this unit, gives its 30 per-seed keys exactly equal to `results/reference/ledger_P06.csv` |

The archived predictions were written on the GPU. CPU inference reproduces them up to a largest absolute difference
of 4.8e-7 (P06), 2.3e-6 (MiniLM) and 1.8e-5 (CodeBERT), with no decision at the 0.5 threshold changed.

## Verification of the distribution

Made on 11 December 2026 on the machine above. Linux means the container images (Debian 12, Python 3.12.7) under
Docker Desktop 29.10.1 with the WSL 2 kernel 6.18 and the GPU above. Archived files were copied and checked by md5
before use.

### Scope

| Platform | Verified |
|---|---|
| Windows 11, x86-64, native | installation from the CUDA and CPU locks, tests, installed wheel, data preparation, analyses, inference of archived checkpoints, and (Verification of this code) the bitwise retraining of one unit |
| Linux, x86-64, `cpu` and `cuda` images | installation, tests, data preparation, analyses, ledger, inference of archived checkpoints on the GPU and the CPU, and the retraining of one unit, which differs from the reported one |
| Linux, native installation | not tested; `.github/workflows/ci.yml` defines it and has not run |
| macOS, ARM processors, GPUs other than the one above | not tested |

| Kind of reproduction | Outcome |
|---|---|
| numerical analysis from the archived predictions | exact on Windows and Linux |
| inference of archived checkpoints | bitwise on the GPU on Linux; on the CPU within 1.8e-5, with no decision changed |
| retraining | bitwise for one unit on Windows; on Linux the retrained unit differs (below) |

### Outcomes

| Check | What was compared | Outcome |
|---|---|---|
| Tests | the tests of the source tree, CPU lock, without raw data | Windows: 394 passed, 13 skipped. Linux (`cpu` image): 394 passed, 13 skipped |
| Environments | the packages installed by each lock against its pins | Windows (CPU lock), `cpu` and `cuda` images: every pin equal; `libinjection-python` left out of the images by default |
| Installed wheel | the wheel in a new environment, run outside any clone | `laftsm --version` and `laftsm list` run; `prepare`, `analyse` and `ledger` exit 2 with a message; with `LAFTSM_HOME` naming the extracted source archive, `laftsm prepare` gives 27 of 27 prepared artefacts byte-identical, without `csic_database.csv` |
| Prepared data on Linux | `laftsm prepare` in the `cpu` and `cuda` images, and each artefact against its Windows counterpart with pandas | 27 of 27 equal: 3 byte-identical, 24 equal in content. The 22 CSV files differ only in their row terminators (no quoted field holds a line break). Two parquet files differ only in the dtype of `label` (int32 on Windows, int64 on Linux). Rows, row order, columns, index, sample identities, labels, folds, every other value and every missing value are identical |
| Prepared check, negative | copies of the Linux artefacts with one change each, checked in the `cpu` image | refused: a changed label, a changed fold, a missing row, a duplicated row, a missing value filled, a CSV row removed and a CSV value changed; the unchanged copy is accepted |
| Analyses | `laftsm analyse labelling` and `laftsm analyse loao_factorial.fold_flags` after `laftsm prepare` | Windows: 8 tables byte-identical to the archived ones; Linux: the same 8 equal in content to the Windows ones. `relabel_summary.json` records the md5 values of its inputs and of the source file of the split, and differs only in these |
| Ledger on Linux | the ledger builder of the `cpu` image on the archived predictions of P06–P11 and P16 | 26,306 of 26,306 reported keys recomputed, every value, count and standard deviation equal; no missing or unreported key. The files are byte-identical after line-end conversion, apart from P16 (below) |
| Inference on Linux, GPU | the archived checkpoints of P06 `attn_m_aug`, P11 MiniLM and P11 CodeBERT (seed 42, 10,612 rows each) in the `cuda` image | all 31,836 probabilities bitwise equal to the archived ones |
| Inference, CPU lock | the same checkpoints on the CPU | Windows: largest absolute differences 4.8e-7, 2.3e-6 and 1.8e-5; Linux: 6.6e-7, 2.1e-6 and 8.3e-6; no decision at 0.5 changed |
| Training on Linux, GPU | the unit P06, Holdout, `attn_m_aug`, seed 42, retrained in the `cuda` image through `laftsm run loao_factorial.run` | ran to completion. Training and validation sets and FastText weights identical (md5); network weights different (below) |

The comparison of prepared artefacts written on another platform (`laftsm.utils.content_digest`) admits two
differences and no other. In a CSV file, CRLF outside quoted fields counts as LF; every other byte must be equal. In a
parquet file, an int32 column counts as int64; the shape, column names and order, other dtypes, index, values (floats
in their shortest exact form), the Python types of the values of object columns and the positions of missing values
must be equal. Each content digest (SHA-256, `src/laftsm/data/prepared_content.json`) is bound to the md5 of the
reported artefact in `results/reference/prepared.md5` and was computed from an artefact with those bytes. Tests
cover each admitted difference and nineteen changes that must be refused.

**P16 ledger.** On Linux, `ledger_P16.csv` lists its rows in another order, and its column `prediction_files_md5`
holds another value. This column records the md5 of the md5 values of the 84 prediction files of P16, taken in the
order in which the platform sorts their paths. Windows sorts them without regard to case and Linux with it, so the
files of `holdout` come between those of `Error-Based` and `Residual` on Windows and after those of `Union-Based` on
Linux. Taken in the Windows order, the same files give the reported value
(`eb90a2bbb5fe82ed357bb25d3ab7ec5d`). The row order follows the same sorting. Every key, value, count and standard
deviation is equal. The column is provenance: `laftsm ledger --compare` compares the columns `value`, `k`, `n` and
`sd_across_seeds` key by key, and no part of the package reads `prediction_files_md5`. A run record holds the md5 of
each output file as written on its own output root, and its fingerprint holds the package, settings, invocations,
raw files and upstream fingerprints; neither depends on this column.

**Retraining on Linux.** The retrained unit is a successful execution in the `cuda` image and not an exact
reproduction of the reported unit:

| Comparison with the reported unit | Value |
|---|---|
| epochs (early stopping) | 31; reported 23 |
| decisions at 0.5 that differ | 4 of 10,612 rows |
| largest / mean absolute probability difference | 0.49 / 0.0022 |
| ledger keys of the unit equal | 11 of 30 |
| largest difference of a ledger value | 0.024 (a key over 42 rows) |
| changed keys within the range of the five reported seeds of the cell | 17 of 19; 2 outside it |

The range of the five seeds describes the observed variation of the reported runs; it is not an equivalence test.
The losses differ from the first epoch. Probes with synthetic tensors point to the initialisation of the layers. In
the Windows and Linux builds of PyTorch 2.11.0, the CPU operation `uniform_(a, b)` gives some values that differ in
the last bit (for example 0.0830007866 and 0.0830007941); `rand` and `randn` agree, and the CPU and CUDA builds of
one system agree. The layers are initialised with `uniform_`, so the same seed gives slightly different initial
weights on the two systems. The same probes found the data, the random streams of NumPy and PyTorch, the dropout
masks on the GPU and the forward computation of a trained network bitwise equal across the two systems. These probes
support this explanation; they do not exclude every other source of difference. The initialisation and training
procedures are those of the reported runs.

### Measurements

| Measurement (Linux, `cuda` image, the unit above) | Value |
|---|---|
| training time recorded by the unit (31 epochs) | 78.0 s (the archived Windows run: 39.0 s for 23 epochs) |
| `laftsm run` from start to end, container start included | 89.8 s |
| largest GPU memory in use (device total, sampled every 0.5 s; 0 MiB idle) | 554 MiB |
| largest memory of the container (cgroup `memory.peak`) | 3,405,058,048 bytes (3.2 GiB) |

These values describe this one unit. The memory of other experiments, the transformer experiments in particular, was
not measured.

| Size | Value |
|---|---|
| wheel / source archive | about 275 kB / 1.07 MB |
| image `cpu` / `cuda` / `cpu` with `libinjection-python` (uncompressed) | 2.46 / 12.36 / 2.49 GB |
| virtual environment of the CPU lock, Windows | 1.3 GiB |
| model cache after `laftsm prepare --pretrained` | 2.8 GiB |
| output root after the unit above (prepared data, checkpoint, predictions, records) | 58 MiB |
| prepared data (output root after `laftsm prepare`) | 14 MiB |

Measured on the archived outputs of the reported runs (not on a repeated run): checkpoints 44.8 GiB, predictions
880 MiB, intermediate outputs 2.0 GiB, recorded training time 74.8 h over 1,944 units on the Windows machine above.
The time and memory of the complete workflow in the containers were not measured.

## Commands

| Command | Status |
|---|---|
| `pip install -r requirements/research-lock-cu128.txt`, `pip install -r requirements/release-additions.txt`, `pip install -e ".[test,baselines]"`, `pytest` | verified in a fresh virtual environment on Windows. The additions install exactly their three packages, `pip check` finds no broken requirement, and the tests pass. On Linux the lock was installed in the `cuda` image (with `requirements/linux-constraints.txt`). macOS was not tried. |
| `pip install -r requirements/research-lock-cpu.txt` | verified in a fresh virtual environment on Windows and in the `cpu` image |
| installed wheel, outside a clone | `laftsm --version` and `laftsm list` run; the other commands exit 2 with a message, or run with `LAFTSM_HOME` naming a clone or the extracted source archive (verified) |
| `docker compose build cpu`, `docker compose build cuda` | verified; also `--build-arg WITH_LIBINJECTION=1`, which compiles `libinjection-python` 1.1.6 and removes the compiler. The images run as a non-root user and hold no data, model or version history. Files written to the mounted folders belong to the user given by `LAFTSM_UID` and `LAFTSM_GID` (verified with 1234 on a Linux file system); a mounted output folder owned by root makes the commands fail with a permission error. The model cache volume kept the downloaded models across containers. The workflow file `.github/workflows/ci.yml` was not run on GitHub; its commands were run on this machine. |
| `laftsm list`, `laftsm list --order` | verified |
| `laftsm prepare` | verified (L1), again in a fresh output root with this release: 27 of 27 artefacts equal, and its record written; in the `cpu` and `cuda` images 27 of 27, 24 of them equal in content. Without `csic_database.csv` it completes and names the operations that need the file. |
| `laftsm prepare --download` | partly verified. The two Spider files were downloaded from their recorded links and matched their sha256. The Superviz25-SQL link answered and was not downloaded. The two Kaggle files have no direct link. Tests with a local server cover the checksum states, existing files and interrupted downloads. |
| `laftsm prepare --pretrained` | verified. Into an empty cache, it downloaded the two recorded revisions and nothing else; both models then loaded offline at these revisions. Tests cover a cache whose `main` reference points to another revision. |
| `laftsm analyse <experiment or operation>` | verified. The analysis functions were verified on the archived outputs (R1; all rewritten tables byte-identical). Through the command, `laftsm analyse labelling` and `laftsm analyse loao_factorial.fold_flags` were run after `laftsm prepare` in a fresh output root: 8 files, byte-identical. For the one-unit installation above, `loao_factorial.lock_overlap_table` ran, and the analyses that need the complete grid refused it. Tests cover the refusals of missing, unrecorded or partial inputs. |
| `laftsm ledger --compare` | partly verified. The ledger builders and the comparison, run on the archived outputs, give every reported key equal, with no missing or unreported key. Through the command, only the refusal of an incomplete output root was run: the archived outputs carry no run records, and a complete run was not repeated. Tests cover the separation of value differences from structural ones. |
| `laftsm run <experiment or operation>` | partly verified. Training through the command was run for one unit (separate installation above), with its record, the reuse of its outputs, and the refusals of a changed prediction file, a changed prepared artefact, another override and another configuration in the same output root. With real processes, also the refusals of missing raw files, of outputs without a record and of an upstream step that has not completed. The other run operations were not run through the command. |
| `laftsm all` | partly verified. Tests that replace each worker process cover the dependency order (the ledger is built and compared once, after every step whose outputs it reads), the reuse of completed operations and the prerequisite check. With real processes, only the prerequisite check was run. A complete run was not repeated. |

## Limitations

- **Archived checkpoints are not reused by `laftsm run`.** A run's reuse check includes the md5 of the training
  implementation, which this consolidation changed (moved modules, the reuse and environment checks). `laftsm run`
  therefore retrains, and `laftsm analyse` works on the outputs of runs made with this code. The archived outputs
  are not distributed.
- **Trained weights depend on the hardware and software.** Bitwise equality was shown for one retrained unit on the
  machine above. Other GPUs, drivers or library versions can change the weights and, slightly, the results. Retraining
  on Linux does not reproduce the reported weights: the one unit retrained in the `cuda` image ran to completion and
  differed from the reported unit in 19 of its 30 ledger keys, by at most 0.024 (Verification of the distribution).
  Probes point to the last-bit differences of the PyTorch initialisation between the Windows and Linux builds.
  `laftsm ledger --compare` then reports changed values for retrained neural experiments. The prepared data, the
  analyses of archived predictions and the inference of archived checkpoints agree across the two systems.
- **Only one unit was retrained.** The equivalence of every other training run rests on the static comparison
  (R3) and on the inference and analysis checks, not on retraining.
- **Latencies** are specific to the machine and to the load on it during measurement.
- **External prerequisites.** The CRS baseline needs Docker and the pinned image on the host; it does not run in the
  container images, so `laftsm all` and the complete reproduction run on a host with Docker. The transformer
  experiments need the pretrained models at the recorded revisions. Superviz25-SQL and CSIC 2010 are needed by the
  experiments named above.
- **Platforms.** Verified: Windows 11 on x86-64 (native), and Linux on x86-64 in the container images, with the GPU
  above for the `cuda` image. Not tested: a native Linux installation outside the images, other GPUs, ARM processors
  and macOS. An output root shared between the host and the containers was not tested.
- **P16 provenance.** The column `prediction_files_md5` of `ledger_P16.csv`, and the order of its rows, depend on
  how the platform sorts paths (Verification of the distribution); the values do not.
- **Private parts.** The adversarial evaluation and the annotation are not part of this repository.
