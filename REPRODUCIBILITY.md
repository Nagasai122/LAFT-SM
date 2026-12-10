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

The package runs from a clone of the repository, installed in editable mode (`pip install -e .`). It reads
`configs/` and `results/reference/` from the clone. An installed wheel alone does not contain them, and the commands
refuse to run without them.

`requirements/research-lock-cu128.txt` records the environment of the reported runs and is kept as it was.
`requirements/release-additions.txt` lists the packages this release adds: `skops`, which stores the classical
checkpoints written by this release (the reported runs stored joblib files), and its dependencies `prettytable` and
`wcwidth`.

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

## Commands

| Command | Status |
|---|---|
| `pip install -r requirements/research-lock-cu128.txt`, `pip install -r requirements/release-additions.txt`, `pip install -e ".[test,baselines]"`, `pytest` | verified in a fresh virtual environment on Windows. The additions install exactly their three packages, `pip check` finds no broken requirement, and the tests pass. Linux and macOS were not tried. |
| installed wheel, outside a clone | not supported; the commands exit 2 with a message (checked) |
| `laftsm list`, `laftsm list --order` | verified |
| `laftsm prepare` | verified (L1), again in a fresh output root with this release: 27 of 27 artefacts equal, and its record written |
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
  machine above. Other GPUs, drivers or library versions can change the weights and, slightly, the results.
- **Only one unit was retrained.** The equivalence of every other training run rests on the static comparison
  (R3) and on the inference and analysis checks, not on retraining.
- **Latencies** are specific to the machine and to the load on it during measurement.
- **External prerequisites.** The CRS baseline needs Docker and the pinned image. The transformer experiments need
  the pretrained models at the recorded revisions. Superviz25-SQL and CSIC 2010 are needed by the experiments named
  above.
- **Private parts.** The adversarial evaluation and the annotation are not part of this repository.
