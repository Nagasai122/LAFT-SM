"""The experiments of the study, their operations and the data that flow between them.

Every operation names the output folders it reads and writes (relative to the output root: ``data``,
``predictions/<stage>``, ``models/<stage>``, ``stages/<stage>``, ``work/<name>``, ``fold_integrity_runs``). The
order of the pipeline is derived from these folders, so an operation runs after every operation that writes a folder
it reads. The folders of the analyses were taken from file-access traces of the archived analysis code; those of the
run operations from their source.

Stage identifiers (P06 to P23) are those of the archived run; they name the output folders and the ledger keys.

Each operation is tagged:

- ``prespecified``: defined in the stage plan before the stage was run;
- ``posthoc``: added after results of the stage were read;
- ``mixed``: writes tables of both kinds (see ``TABLE_TAGS``).

The reported invocations of the run operations are in ``configs/reported.yaml`` (section ``experiments``).
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Callable

RUN, ANALYSE = "run", "analyse"
PRESPECIFIED, POSTHOC, MIXED = "prespecified", "posthoc", "mixed"


@dataclass(frozen=True)
class Operation:
    """One function of an experiment module."""

    name: str                                  # <experiment>.<function>
    kind: str                                  # RUN or ANALYSE
    tag: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    takes_argv: bool = False
    analysis_argv: tuple[tuple[str, ...], ...] = ((),)   # invocations of an analysis (runs: configs/reported.yaml)
    needs: tuple[str, ...] = ()               # prerequisites outside the output root (raw files, Docker, models)
    note: str = ""

    @property
    def experiment(self) -> str:
        return self.name.rsplit(".", 1)[0]

    def function(self) -> Callable:
        module, func = self.name.rsplit(".", 1)
        package = "laftsm.labelling" if module == "limits" else "laftsm.experiments"
        return getattr(importlib.import_module(f"{package}.{module}"), func)


@dataclass(frozen=True)
class Experiment:
    name: str
    stages: tuple[str, ...]
    question: str
    operations: tuple[Operation, ...] = field(default_factory=tuple)


def _op(name, kind, tag, reads, writes, **kw) -> Operation:
    return Operation(name, kind, tag, tuple(reads), tuple(writes), **kw)


P06_FT = "models/_fasttext/P06"
FOLD_FLAGS = "gates/GATE1_flags_by_fold.csv"        # flags of the augmented folds (fold_flags)
P03_SUMMARY = "stages/P03/relabel_summary.json"      # md5 values of the corrected labelling, checked on every load
P03_RULES = "stages/P03/tables/p01_corrected"         # rule-overlap tables of the corrected labelling
P12_ROWS = "stages/P12/tables/row_set_md5.json"      # md5 of the Superviz25-SQL row sets, checked by the P12 runs
CSIC = "raw:csic_database.csv"
HF = "model:microsoft/codebert-base, sentence-transformers/all-MiniLM-L6-v2"
LIBINJECTION = "package:libinjection"       # optional extra laftsm[baselines]

EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment("loao_factorial", ("P06", "P06b", "P19"),
               "Effects of markers, augmentation, pooling and Mixup under LOAO and Holdout; obfuscation hold-out", (
        _op("loao_factorial.run", RUN, PRESPECIFIED, ["data", P03_SUMMARY],
            ["predictions/P06", "predictions/P06b", "models/P06", "models/P06b", P06_FT, "models/_fasttext/P06b",
             "fold_integrity_runs"], takes_argv=True),
        _op("loao_factorial.fold_flags", ANALYSE, PRESPECIFIED, ["reference:inputs/P04", "data"], [FOLD_FLAGS],
            note="reads the two recorded fold-integrity tables of P04 (results/reference/inputs/P04)"),
        _op("loao_factorial.tables", ANALYSE, PRESPECIFIED,
            ["predictions/P06", "predictions/P06b", "data", FOLD_FLAGS], ["stages/P06"]),
        _op("loao_factorial.lock_overlap_table", ANALYSE, PRESPECIFIED,
            ["models/P06", "predictions/P06", P03_SUMMARY, "data", "fold_integrity_runs"], ["stages/P06"]),
        _op("loao_factorial.supplementary_tables", ANALYSE, MIXED,
            ["models/P06", "models/P06b", "predictions/P06", "predictions/P06b", P03_SUMMARY, "data", FOLD_FLAGS],
            ["stages/P06"]),
        _op("loao_factorial.holdout_tables", ANALYSE, PRESPECIFIED, ["predictions/P06", "data"], ["stages/P19"]),
    )),
    Experiment("nested_selection", ("P06c",), "Selection of the configuration inside each outer LOAO fold", (
        _op("nested_selection.run", RUN, PRESPECIFIED, ["data", P03_SUMMARY], ["predictions/P06c", "models/P06c"],
            takes_argv=True),
        _op("nested_selection.tables", ANALYSE, PRESPECIFIED, ["predictions/P06c", "stages/P06"], ["stages/P06c"]),
    )),
    Experiment("rule_disjoint", ("P07",), "Markers that share a rule with the held-out family removed in training and test", (
        _op("rule_disjoint.run", RUN, PRESPECIFIED, ["data", P03_SUMMARY, P03_RULES, P06_FT],
            ["predictions/P07", "models/P07", "models/_fasttext/P07"], takes_argv=True),
        _op("rule_disjoint.tables", ANALYSE, PRESPECIFIED,
            ["models/P07", "predictions/P06", "predictions/P07", "stages/P06", "data"], ["stages/P07"]),
    )),
    Experiment("marker_ablation", ("P08",), "Leave-one-marker-out cells and the five-marker cell", (
        _op("marker_ablation.run", RUN, PRESPECIFIED, ["data", P03_SUMMARY, P06_FT],
            ["predictions/P08", "models/P08", "models/_fasttext/P08"], takes_argv=True),
        _op("marker_ablation.tables", ANALYSE, PRESPECIFIED,
            ["models/P08", "predictions/P06", "predictions/P08", P03_SUMMARY, "stages/P06", "data"], ["stages/P08"]),
        _op("marker_ablation.posthoc_tables", ANALYSE, POSTHOC,
            ["predictions/P06", "predictions/P08", P03_SUMMARY, "data"], ["stages/P08"]),
    )),
    Experiment("capacity_sensitivity", ("P08b",), "Dropout and hidden-width variants of the reported cell", (
        _op("capacity_sensitivity.run", RUN, PRESPECIFIED, ["data", P03_SUMMARY, P06_FT],
            ["predictions/P08b", "models/P08b", "models/_fasttext/P08b"], takes_argv=True,
            note="stage plan written on 2026-12-08, before its cells were trained, to reproduce a table of the first paper"),
        _op("capacity_sensitivity.tables", ANALYSE, PRESPECIFIED, ["predictions/P06", "predictions/P08b"], ["stages/P08b"]),
    )),
    Experiment("baselines", ("P09", "P10", "P10crs"),
               "Marker-only models, TF-IDF models, libinjection, the labelling rules and the OWASP Core Rule Set", (
        _op("baselines.run_classical", RUN, PRESPECIFIED, ["data", P03_SUMMARY],
            ["predictions/P09", "predictions/P10", "models/P09", "models/P10"], takes_argv=True, needs=(LIBINJECTION,)),
        _op("baselines.run_crs", RUN, PRESPECIFIED, ["data", P03_SUMMARY],
            ["predictions/P10crs", "models/P10crs", "work/crs"], needs=("docker:owasp/modsecurity-crs",),
            note="ModSecurity with the OWASP Core Rule Set in Docker, image pinned by digest"),
        _op("baselines.tables", ANALYSE, PRESPECIFIED, ["models/P09", "predictions/P09", "data"], ["stages/P09"],
            analysis_argv=(("P09",), ("P10",)), takes_argv=True),
        _op("baselines.crs_tables", ANALYSE, PRESPECIFIED, ["predictions/P10crs", "data"], ["stages/P10"]),
        _op("baselines.benign_subset_fpr", ANALYSE, PRESPECIFIED,
            ["predictions/P10", "predictions/P10crs", "work/crs", "data"], ["stages/P10"],
            note="P10 plan item 4; implemented after the stage tables"),
    )),
    Experiment("transformers", ("P11",), "Fine-tuned CodeBERT and MiniLM", (
        _op("transformers.run", RUN, PRESPECIFIED, ["data", P03_SUMMARY], ["predictions/P11", "models/P11"],
            takes_argv=True, needs=(HF,)),
        _op("transformers.tables", ANALYSE, PRESPECIFIED, ["models/P11", "predictions/P11", "data"], ["stages/P11"]),
    )),
    Experiment("superviz_transfer", ("P12", "P12a", "P12b", "P12c"),
               "Transfer to Superviz25-SQL; leave-one-technique-out and leave-one-tamper-out", (
        _op("superviz_transfer.prepare_data", RUN, PRESPECIFIED, [], ["work/superviz", P12_ROWS],
            needs=("raw:superviz25/dataset.csv",)),
        _op("superviz_transfer.run_transfer", RUN, PRESPECIFIED,
            ["work/superviz", P12_ROWS, "models/P06", "predictions/P06", P06_FT, "models/P10", "predictions/P10",
             "models/P11", "predictions/P11"], ["predictions/P12a", "models/P12a"], takes_argv=True, needs=(HF,)),
        _op("superviz_transfer.run_techniques", RUN, PRESPECIFIED, ["work/superviz", P12_ROWS],
            ["predictions/P12b", "predictions/P12c", "models/P12b", "models/P12c"], takes_argv=True, needs=(HF,)),
        _op("superviz_transfer.tables", ANALYSE, PRESPECIFIED,
            ["predictions/P12a", "predictions/P12b", "predictions/P12c", "work/superviz"], ["stages/P12"],
            analysis_argv=(("a", "b", "c"),), takes_argv=True),
    )),
    Experiment("out_of_taxonomy", ("P13",), "The hand-written out-of-taxonomy payloads and hard benign queries", (
        _op("out_of_taxonomy.run", RUN, PRESPECIFIED,
            ["stages/P01", "predictions/P06", "models/P06", P06_FT, "predictions/P09", "models/P09", "predictions/P10",
             "models/P10", "predictions/P10crs", "work/crs", "predictions/P11", "models/P11"], ["predictions/P13"],
            takes_argv=True, needs=(HF, LIBINJECTION)),
        _op("out_of_taxonomy.tables", ANALYSE, PRESPECIFIED, ["predictions/P13", "stages/P01"], ["stages/P13"]),
        _op("out_of_taxonomy.overlap_tables", ANALYSE, MIXED,
            ["models/P06", "models/P09", "models/P10", "models/P11", "predictions/P13", "stages/P01", P03_SUMMARY,
             "work/crs", "data"], ["stages/P13"]),
    )),
    Experiment("escalation_gate", ("P14", "P14b"), "The three-way escalation gate and its fold-matched tiebreakers", (
        _op("escalation_gate.run", RUN, PRESPECIFIED, ["data", "stages/P01", "predictions/P06", "models/P06", P06_FT],
            ["predictions/P14"], takes_argv=True),
        _op("escalation_gate.tables", ANALYSE, PRESPECIFIED,
            ["predictions/P11", "predictions/P13", "predictions/P14", "stages/P01"], ["stages/P14"]),
        _op("escalation_gate.supplementary_tables", ANALYSE, MIXED,
            ["models/P11", "predictions/P06", "predictions/P11", "predictions/P13", "predictions/P14", P03_SUMMARY,
             "stages/P06", "data"], ["stages/P14"]),
        _op("escalation_gate.sensitivity_tables", ANALYSE, PRESPECIFIED,
            ["predictions/P11", "predictions/P14", "data"], ["stages/P14b"],
            note="stage plan written on 2026-12-08, after P14 closed and before any of its values"),
    )),
    Experiment("domain_shift", ("P16",), "CSIC 2010 domain shift and the Mahalanobis domain gate", (
        _op("domain_shift.run", RUN, PRESPECIFIED, ["data", "predictions/P06", "models/P06", P06_FT],
            ["predictions/P16"], takes_argv=True, needs=(CSIC,)),
        _op("domain_shift.gate_scores", RUN, POSTHOC, ["data", "predictions/P06", "models/P06", P06_FT],
            ["predictions/P16"], needs=(CSIC,)),
        _op("domain_shift.tables", ANALYSE, PRESPECIFIED, ["predictions/P06", "predictions/P16"], ["stages/P16"]),
        _op("domain_shift.scorer_tables", ANALYSE, POSTHOC, ["predictions/P16", P03_SUMMARY, "stages/P23", "data"],
            ["stages/P16"], note="reads the ledger (stages/P23)"),
        _op("domain_shift.coverage_sweep", ANALYSE, POSTHOC, ["predictions/P16", "stages/P23"], ["stages/P16"],
            note="reads the ledger (stages/P23)"),
    )),
    Experiment("context_fusion", ("P16cf",), "Residual context fusion of HTTP context on CSIC 2010", (
        _op("context_fusion.run", RUN, PRESPECIFIED, ["predictions/P06", "models/P06", P06_FT],
            ["predictions/P16cf", "models/P16cf"], takes_argv=True, needs=(CSIC,)),
        _op("context_fusion.tables", ANALYSE, PRESPECIFIED, ["predictions/P16cf"], ["stages/P16cf"]),
        _op("context_fusion.extra_tables", ANALYSE, POSTHOC, ["predictions/P16cf"], ["stages/P16cf"]),
    )),
    Experiment("continual", ("P17",), "Continual learning over a window schedule", (
        _op("continual.run", RUN, PRESPECIFIED, ["data", "predictions/P06", "models/P06", P06_FT], ["predictions/P17"],
            takes_argv=True, needs=(CSIC,)),
        _op("continual.diagnostics", RUN, POSTHOC, ["data", "predictions/P06", "models/P06", P06_FT],
            ["predictions/P17diag"], takes_argv=True, needs=(CSIC,),
            note="patches one update behaviour in memory (learning rate zero, or BatchNorm kept in evaluation mode)"),
        _op("continual.tables", ANALYSE, PRESPECIFIED, ["predictions/P17"], ["stages/P17"]),
        _op("continual.diagnostic_tables", ANALYSE, POSTHOC,
            ["predictions/P17", "predictions/P17diag", P03_SUMMARY, "data"], ["stages/P17"]),
    )),
    Experiment("geometry", ("P18", "P18b"), "Latent geometry within folds; Holdout projections and cluster metrics", (
        _op("geometry.run", RUN, PRESPECIFIED, ["data", "predictions/P06", "models/P06", P06_FT], ["stages/P18"],
            takes_argv=True),
        _op("geometry.run_holdout", RUN, PRESPECIFIED, ["data", "predictions/P06", "models/P06", P06_FT, "work/superviz"],
            ["work/p18b", "stages/P18b", "figures"],
            note="stage plan written on 2026-12-08, before any of its values"),
        _op("geometry.holdout_metrics", ANALYSE, PRESPECIFIED, [P03_SUMMARY, "data", "work/p18b"], ["stages/P18b"]),
    )),
    Experiment("efficiency", ("P20",), "Latency of the fast path, the gate and the tiebreakers", (
        _op("efficiency.run", RUN, PRESPECIFIED, ["data", "predictions/P06", "models/P06", P06_FT, "models/P11"],
            ["work/latency"], takes_argv=True, needs=(HF,),
            note="timings are measured again in every run and are not expected to repeat"),
        _op("efficiency.tables", ANALYSE, PRESPECIFIED, ["stages/P14", "work/latency"], ["stages/P20"]),
        _op("efficiency.supplementary_tables", ANALYSE, MIXED,
            ["models/P06", "models/P11", "predictions/P06", "predictions/P11", "predictions/P14", "stages/P14",
             "work/latency"], ["stages/P20"]),
    )),
    Experiment("statistics", ("P21", "P99"), "The prespecified statistical plan and post-hoc transformer comparisons", (
        _op("statistics.tables", ANALYSE, PRESPECIFIED,
            ["predictions/P06", "predictions/P07", "predictions/P09", "predictions/P11", "predictions/P12b",
             "predictions/P12c", "data"], ["stages/P21"], analysis_argv=(("primary",), ("p12",)), takes_argv=True),
        _op("statistics.posthoc_tables", ANALYSE, POSTHOC, ["predictions/P06", "predictions/P11", "predictions/P16cf"],
            ["stages/P99"]),
    )),
    Experiment("labelling", ("P03",), "Limits of the corrected labelling", (
        _op("limits.tables", ANALYSE, POSTHOC, ["data"],
            [f"stages/P03/tables/{t}.csv" for t in ("constructs_by_corrected_family", "k8_branches", "residual_composition")]),
    )),
)

#: Operations of the data preparation (``laftsm prepare``), in order.
PREPARE = (
    ("laftsm.data.merged", "build", ("raw:Modified_SQL_Dataset.csv", "raw:spider_train.parquet", "raw:spider_val.parquet")),
    ("laftsm.data.corpus", "build", ()),
    ("laftsm.labelling.relabel", "build", ()),
)
PREPARE_WRITES = ("data", "stages/P01", P03_SUMMARY, P03_RULES)

#: The ledger (``laftsm ledger``): builders and their arguments. P15 and P15b are private and left out.
LEDGER = (
    ("laftsm.ledger.core", "build", ()),
    ("laftsm.ledger.extended", "build", ("P12", "P13", "P14", "P18", "P19", "P20", "P21")),
    ("laftsm.ledger.new_stages", "build", ("--without-adversarial",)),
)
LEDGER_READS = ("predictions/P06", "predictions/P07", "predictions/P08", "predictions/P09", "predictions/P10",
                "predictions/P10crs", "predictions/P11", "predictions/P12a", "predictions/P12b", "predictions/P12c",
                "predictions/P13", "predictions/P14", "predictions/P16", "stages/P01", "stages/P08b", "stages/P13",
                "stages/P14b", "stages/P16cf", "stages/P17", "stages/P18", "stages/P18b", "stages/P19", "stages/P21",
                "data", "work/latency")
LEDGER_WRITES = ("stages/P23",)

#: Parts of the study that this repository does not run, with the reason.
EXCLUDED = {
    "adversarial (P15, P15b)": "private; its ledger values are not part of results/reference",
    "family annotation and labelling decision (P02, P03 decision)": "private; depends on annotation records",
    "fold-integrity trace (P04)": "not rerun; two of its tables are recorded inputs (results/reference/inputs/P04)",
    "timing probe (P05)": "not rerun; it planned the compute budget and feeds no reported value",
}

#: Tags of the individual tables of the operations tagged MIXED.
TABLE_TAGS = {
    "loao_factorial.supplementary_tables": {
        "flags_by_cell_fold.csv": "provenance", "flags_by_labelling_fold.csv": "provenance",
        "holdout_macro_without_residual_core_seeds.csv": POSTHOC},
    "out_of_taxonomy.overlap_tables": {
        "oot_items_in_training_by_scope.csv": POSTHOC, "oot_items_labelling_and_overlap.csv": POSTHOC,
        "oot_subsets_by_run.csv": MIXED},
    "escalation_gate.supplementary_tables": {
        "changed_rows_by_kind_core_seeds.csv": PRESPECIFIED, "fold_flags.csv": "provenance",
        "posthoc_missed_rows_profile_by_seed.csv": POSTHOC},
    "efficiency.supplementary_tables": {"comparison_ratios.csv": POSTHOC, "raw_timing_files.csv": "provenance"},
}


def operations(kind: str | None = None) -> list[Operation]:
    return [op for e in EXPERIMENTS for op in e.operations if kind is None or op.kind == kind]


def experiment(name: str) -> Experiment:
    for e in EXPERIMENTS:
        if e.name == name:
            return e
    raise KeyError(f"unknown experiment {name!r}; known: {', '.join(e.name for e in EXPERIMENTS)}")


def producers() -> dict[str, list[str]]:
    """Folder -> names of the steps that write it (``prepare``, operations, ``ledger``)."""
    out: dict[str, list[str]] = {f: ["prepare"] for f in PREPARE_WRITES}
    for op in operations():
        for f in op.writes:
            out.setdefault(f, []).append(op.name)
    for f in LEDGER_WRITES:
        out.setdefault(f, []).append("ledger")
    return out


def _reads(step: str) -> tuple[str, ...]:
    if step == "prepare":
        return ()
    if step == "ledger":
        return LEDGER_READS
    return next(op.reads for op in operations() if op.name == step)


def depends_on(step: str) -> list[str]:
    """Steps that write a path that ``step`` reads, or a path inside it (``step`` excluded).

    A step that writes a whole folder is not taken to write every file of it: a read of one named file depends on
    the steps that name that file, so that a stage's run records and its later tables can share a folder.
    """
    w = producers()
    return sorted({p for r in _reads(step) for f, ps in w.items() if f == r or f.startswith(r + "/")
                   for p in ps if p != step})


def order() -> list[str]:
    """Every step in dependency order: prepare, run operations, analyses and the ledger.

    Within the constraints, run operations come before analyses and steps keep the order of EXPERIMENTS. A folder
    written by several steps (an experiment's tables, for instance) is complete only when all of them have run.
    """
    steps = ["prepare"] + [op.name for op in operations(RUN)] + [op.name for op in operations(ANALYSE)] + ["ledger"]
    deps = {s: set(depends_on(s)) for s in steps}
    done: list[str] = []
    while len(done) < len(steps):
        ready = [s for s in steps if s not in done and deps[s] <= set(done)]
        if not ready:
            raise RuntimeError(f"cyclic dependencies among {sorted(set(steps) - set(done))}")
        done.append(ready[0])
    return done
