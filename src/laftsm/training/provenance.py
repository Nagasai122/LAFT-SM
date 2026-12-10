"""Recording wrappers for fold integrity (P04; the same wrappers stay active
in later training stages).

Each wrapper records, at the moment a component is fitted, the identifiers
of the rows it receives. A row identifier is the md5 of the query text (the
`query_id` of the corpus index). Arrays lose the text, so identity is
carried by a registry: every producer of a derived object (tokeniser,
embedding matrix) registers the identifiers of its rows under the object,
and every consumer looks the object up. An object that is not found is
recorded as untraced, which fails its assertion.

Nothing here changes what the wrapped function computes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def qid(q: str) -> str:
    return hashlib.md5(q.encode("utf-8")).hexdigest()


import re as _re  # noqa: E402

_SELF_EQ = _re.compile(r"\b(\d+)\s*=\s*\1\b")


class Recorder:
    def __init__(self, out_dir: Path, seed, labelling: str, run_tag: str):
        self.out = Path(out_dir)
        (self.out / "sets").mkdir(parents=True, exist_ok=True)
        self.seed, self.labelling, self.run_tag = seed, labelling, run_tag
        self.reg: dict = {}
        self.fold = None
        self.cell = None
        self.events: list = []
        self.fold_sets: dict = {}          # fold -> {"train": set, "val": set, "test": set}
        self.derived: dict = {}            # fold -> set of ids of augmented rows
        self.on_new_fold = None

    # -- identity registry
    def register(self, obj, ids):
        # the object itself is held, so that its id cannot be reused by another object
        self.reg[id(obj)] = (list(ids), len(obj), obj)

    def lookup(self, obj):
        e = self.reg.get(id(obj))
        if e is None or e[2] is not obj or e[1] != len(obj):
            return None
        return e[0]

    reg_ids = lookup

    def prune(self, keep):
        """Release every registered object except those in `keep` (memory)."""
        ks = {id(o) for o in keep}
        for k in [k for k in self.reg if k not in ks]:
            del self.reg[k]

    # -- texts on disk (vocabularies, rows written by augmentation), by content
    def put_json(self, obj) -> str:
        body = json.dumps(obj, ensure_ascii=False, sort_keys=True)
        h = hashlib.md5(body.encode("utf-8")).hexdigest()
        d = self.out / "texts"
        d.mkdir(exist_ok=True)
        p = d / f"{h}.json"
        if not p.exists():
            p.write_text(body, encoding="utf-8")
        return h

    # -- sets on disk, deduplicated by content
    def put_set(self, ids) -> str:
        s = sorted(set(ids))
        body = "\n".join(s)
        h = hashlib.md5(body.encode("utf-8")).hexdigest()
        p = self.out / "sets" / f"{h}.txt"
        if not p.exists():
            p.write_text(body, encoding="utf-8")
        return h

    def event(self, component: int, call: str, ids=None, **extra):
        e = {"component": component, "call": call, "fold": self.fold, "seed": self.seed,
             "cell": extra.pop("cell", self.cell), "labelling": self.labelling, "run": self.run_tag,
             "traced": ids is not None,
             "n_rows": None if ids is None else len(ids),
             "n_distinct": None if ids is None else len(set(ids)),
             "set_md5": None if ids is None else self.put_set(ids)}
        e.update(extra)
        self.events.append(e)
        return e

    def new_fold(self, fold: str):
        if self.on_new_fold:
            self.on_new_fold(fold)
        self.fold, self.cell = fold, None
        self.reg.clear()
        self.derived.setdefault(fold, set())

    def dump(self, name: str):
        (self.out / name).write_text(json.dumps(self.events, indent=0), encoding="utf-8")


def install(rec: Recorder, held_out_labellers: dict | None = None):
    """Patch every fitting call of the training path. `held_out_labellers`
    maps a labelling name to a function query -> family, applied to augmented
    rows (design choice 6 of the P04 rationale)."""
    import laftsm.data.loader as loader
    import laftsm.models.tokeniser as tokeniser
    import laftsm.models.fasttext_embedder as fte
    import laftsm.training.trainer as trainer
    import laftsm.data.obfuscation_augmentation as obf_mod
    import laftsm.data.prefix_augmentation as pre_mod
    import laftsm.gate.escalation as zdg
    import laftsm.models.classical as baselines

    held_out_labellers = held_out_labellers or {}

    # ---- 1 split membership
    _mls = loader.make_loao_splits

    def make_loao_splits(split, family):
        rec.new_fold(family)
        tr, va, te = _mls(split, family)
        ids = {k: [qid(q) for q in d["query"]] for k, d in (("train", tr), ("val", va), ("test", te))}
        rec.fold_sets[family] = {k: set(v) for k, v in ids.items()}
        held = lambda d: (d["label"] == 1) & (d["attack_family"] == family)  # noqa: E731
        fam_tr = set(tr.loc[tr["label"] == 1, "attack_family"])
        fam_va = set(va.loc[va["label"] == 1, "attack_family"])
        st, sv, ss = (rec.fold_sets[family][k] for k in ("train", "val", "test"))
        rec.event(1, "make_loao_splits", ids["train"], part="train",
                  held_out_malicious_rows=int(held(tr).sum()), malicious_rows=int((tr["label"] == 1).sum()))
        rec.event(1, "make_loao_splits", ids["val"], part="val",
                  held_out_malicious_rows=int(held(va).sum()), malicious_rows=int((va["label"] == 1).sum()),
                  malicious_families_not_in_train=sorted(fam_va - fam_tr))
        rec.event(1, "make_loao_splits", ids["test"], part="test",
                  malicious_rows=int((te["label"] == 1).sum()),
                  malicious_rows_not_of_held_out_family=int(((te["label"] == 1)
                                                            & (te["attack_family"] != family)).sum()),
                  benign_rows=int((te["label"] == 0).sum()),
                  overlap_train_val=len(st & sv), overlap_train_test=len(st & ss), overlap_val_test=len(sv & ss))
        return tr, va, te

    # ---- identity carriers
    _tok = tokeniser.tokenize_dataframe

    def tokenize_dataframe(queries, *a, **k):
        out = _tok(queries, *a, **k)
        rec.register(out, [qid(q) for q in queries])
        return out

    _gsm = fte.get_sequence_matrix

    def get_sequence_matrix(token_lists, model, *a, **k):
        out = _gsm(token_lists, model, *a, **k)
        ids = rec.lookup(token_lists)
        if ids is not None:
            rec.register(out, ids)
        return out

    # ---- 2, 3 FastText corpus and vocabulary; cache side files (C7)
    _tft, _save, _load = fte.train_fasttext, fte.save_model, fte.load_model
    corpus_of_model: dict = {}

    def train_fasttext(sentences, *a, **k):
        ids = rec.lookup(sentences)
        e = rec.event(2, "train_fasttext", ids, seed_passed="none (the call passes no seed)",
                      extra_args=bool(a or k))
        model = _tft(sentences, *a, **k)
        corpus_tokens = set()
        for s in sentences:
            corpus_tokens.update(s)
        vocab = list(model.wv.index_to_key)
        rec.event(3, "train_fasttext vocabulary", ids, vocabulary_size=len(vocab),
                  corpus_distinct_tokens=len(corpus_tokens),
                  vocabulary_tokens_not_in_corpus=sum(t not in corpus_tokens for t in vocab),
                  vocabulary_json_md5=rec.put_json(vocab),
                  corpus_tokens_json_md5=rec.put_json(sorted(corpus_tokens)),
                  min_count=int(getattr(model, "min_count", -1)))
        corpus_of_model[id(model)] = (e["set_md5"], e["n_rows"], model)
        return model

    def _side(filename):
        return Path(fte.MODEL_DIR) / (str(filename) + ".provenance.json")

    def save_model(model, filename="modified_sql_fasttext_model.bin"):
        _save(model, filename)
        c = corpus_of_model.get(id(model))
        _side(filename).write_text(json.dumps({
            "file": str(filename), "seed": rec.seed, "fold": rec.fold, "labelling": rec.labelling,
            "run": rec.run_tag, "corpus_set_md5": c[0] if c else None, "corpus_rows": c[1] if c else None,
            "fasttext_seed_passed": "none"}, indent=1), encoding="utf-8")

    def load_model(filename="modified_sql_fasttext_model.bin"):
        side = _side(filename)
        found = side.exists()
        prov = json.loads(side.read_text("utf-8")) if found else {}
        want = rec.put_set(rec.fold_sets[rec.fold]["train"]) if rec.fold in rec.fold_sets else None
        shared = getattr(rec, "fasttext_shared_across_seeds", False)   # one FastText fit per fold, shared by its seeds
        match = bool(found and (shared or prov.get("seed") == rec.seed) and prov.get("fold") == rec.fold
                     and prov.get("labelling") == rec.labelling and prov.get("corpus_set_md5") == want)
        rec.event(0, ("negative test of the cache guard: " if getattr(rec, "negative_test", False) else "")
                  + "load_model (cached FastText)", None, file=str(filename), side_file_found=found,
                  side_file=prov, expected_corpus_set_md5=want, side_file_matches_run=match)
        if not match:
            raise RuntimeError(f"cached model {filename}: no side file matching seed, fold and corpus of this run")
        return _load(filename)

    # ---- 4 augmentation
    def _wrap_aug(orig, name):
        def aug(train_df, *a, **k):
            in_ids = [qid(q) for q in train_df["query"]]
            out = orig(train_df, *a, **k)
            new = out.iloc[len(train_df):]
            assert list(out["query"].iloc[:len(train_df)]) == list(train_df["query"])
            new_ids = [qid(q) for q in new["query"]]
            fold_train = rec.fold_sets[rec.fold]["train"]
            allowed = fold_train | rec.derived[rec.fold]
            counts = {}
            mal_new = new[new["label"] == 1]
            # rows that hold a comparison of a number with itself
            self_eq = [bool(_SELF_EQ.search(q)) for q in mal_new["query"]]
            src_self_eq = sum(bool(_SELF_EQ.search(q)) for q in train_df.loc[train_df["label"] == 1, "query"])
            counts["new_malicious_rows_with_number_equal_to_itself"] = int(sum(self_eq))
            counts["input_malicious_rows_with_number_equal_to_itself"] = int(src_self_eq)
            for lab_name, (fn, held_name) in held_out_labellers.items():
                fams = [fn(q) for q in mal_new["query"]]
                counts[f"new_rows_labelled_held_out_family__{lab_name}"] = int(sum(f == held_name(rec.fold) for f in fams))
                counts[f"new_rows_labelled_held_out_family_and_number_equal_to_itself__{lab_name}"] = int(
                    sum(f == held_name(rec.fold) and s for f, s in zip(fams, self_eq)))
                counts[f"new_rows_family_differs_from_source_tag__{lab_name}"] = int(
                    sum(f != t for f, t in zip(fams, mal_new["attack_family"]))) if lab_name == rec.labelling else None
            all_parts = set().union(*rec.fold_sets[rec.fold].values())
            rec.event(4, name, in_ids, seed_passed=k.get("seed", "positional or default"),
                      fraction=k.get("fraction"), input_rows_outside_fold_training_and_derived=len(set(in_ids) - allowed),
                      new_rows=len(new), new_malicious_rows=int(len(mal_new)),
                      new_rows_set_md5=rec.put_set(new_ids),
                      new_rows_json_md5=rec.put_json([{"query": q, "label": int(l), "attack_family": str(f)} for q, l, f in
                                                      zip(new["query"], new["label"], new["attack_family"])]),
                      input_malicious_ids_set_md5=rec.put_set([qid(q) for q in train_df.loc[train_df["label"] == 1, "query"]]),
                      new_rows_equal_to_a_test_row_of_fold=len(set(new_ids) & rec.fold_sets[rec.fold]["test"]),
                      new_rows_equal_to_a_training_row_of_fold=len(set(new_ids) & fold_train),
                      new_rows_equal_to_any_row_of_fold=len(set(new_ids) & all_parts),
                      new_rows_keep_family_tag_of_source=True, **counts)
            rec.derived[rec.fold] |= set(new_ids)
            return out
        return aug

    # ---- 5, 6 classifier training rows; early stopping and checkpoint selection rows
    _train, _rlt = trainer.train, trainer.run_loao_training

    def train(model, train_data, val_data, config, *a, **k):
        tr_ids, va_ids = rec.lookup(train_data["X"]), rec.lookup(val_data["X"])
        common = {"seed_passed": config.get("SEED"), "max_epochs": config.get("MAX_EPOCHS"),
                  "use_markers": bool(config.get("USE_MARKERS")), "model_dir": str(config.get("MODEL_DIR"))}
        rec.event(5, "trainer.train (training rows; batch-normalisation statistics are fitted on these batches)",
                  tr_ids, array_rows=int(len(train_data["X"])), mixup_ratio=config.get("MIXUP_RATIO"), **common)
        rec.event(6, "trainer.train (validation rows: learning-rate schedule, early stopping, checkpoint selection)",
                  va_ids, array_rows=int(len(val_data["X"])), **common)
        return _train(model, train_data, val_data, config, *a, **k)

    def run_loao_training(loao_train_data, loao_val_data, family, base_config, *a, **k):
        rec.cell = family.split("_", 1)[1] if "_" in family else None
        try:
            return _rlt(loao_train_data, loao_val_data, family, base_config, *a, **k)
        finally:
            pass

    # ---- 8, 9 Mahalanobis fit rows; OOD threshold rows
    _gfit = zdg.ZeroDayGate.fit

    def gate_fit(self, X_train, M_train, markers_train, y_train, X_val, M_val, markers_val, *a, **k):
        rec.event(8, "ZeroDayGate.fit (Mahalanobis fit rows)", rec.lookup(X_train), cell="config_c",
                  seed_passed="not applicable (closed-form estimate)", array_rows=int(len(X_train)),
                  tiebreaker_object_id=id(self.codebert) if hasattr(self, "codebert") else None)
        rec.event(9, "ZeroDayGate.fit (rows that set the OOD threshold)", rec.lookup(X_val), cell="config_c",
                  seed_passed="not applicable (percentile)", array_rows=int(len(X_val)),
                  ood_coverage=k.get("ood_coverage", a[0] if a else 0.95))
        return _gfit(self, X_train, M_train, markers_train, y_train, X_val, M_val, markers_val, *a, **k)

    # ---- 11 TF-IDF vocabulary
    _tfit = baselines.TfidfLinearBaseline.fit

    def tfidf_fit(self, queries, labels):
        ql = list(queries)
        ids = [qid(q) for q in ql]
        _tfit(self, queries, labels)
        analyzer = self.vectorizer.build_analyzer()
        grams = set()
        for q in ql:
            grams.update(analyzer(q))
        vocab = self.vectorizer.vocabulary_
        rec.event(11, f"TfidfLinearBaseline.fit ({getattr(self, 'name', '')})", ids, cell="tfidf baseline",
                  seed_passed="none (no random_state in the call)", vocabulary_size=len(vocab),
                  vocabulary_json_md5=rec.put_json(sorted(vocab)),
                  vocabulary_terms_not_in_training_rows=sum(t not in grams for t in vocab))

    patches = [
        (loader, "make_loao_splits", make_loao_splits),
        (tokeniser, "tokenize_dataframe", tokenize_dataframe),
        (fte, "get_sequence_matrix", get_sequence_matrix),
        (fte, "train_fasttext", train_fasttext), (fte, "save_model", save_model), (fte, "load_model", load_model),
        (obf_mod, "augment_with_structural_obfuscation",
         _wrap_aug(obf_mod.augment_with_structural_obfuscation, "augment_with_structural_obfuscation")),
        (pre_mod, "augment_with_adversarial_prefix",
         _wrap_aug(pre_mod.augment_with_adversarial_prefix, "augment_with_adversarial_prefix")),
        (trainer, "train", train), (trainer, "run_loao_training", run_loao_training),
        (zdg.ZeroDayGate, "fit", gate_fit),
        (baselines.TfidfLinearBaseline, "fit", tfidf_fit),
    ]
    for mod, name, fn in patches:
        _ORIG.append((mod, name, getattr(mod, name)))
        setattr(mod, name, fn)
    return {name: fn for _, name, fn in patches}


_ORIG: list = []


def uninstall():
    """Restore every patched attribute (the driver installs once per unit)."""
    while _ORIG:
        mod, name, fn = _ORIG.pop()
        setattr(mod, name, fn)


def install_light(rec: Recorder):
    assert not _ORIG, "wrappers already installed"
    return install(rec, None)
