"""Analysis of the second batch of revision runs (batch 2 of research/paper/EXPERIMENT_LOG.md).

Reads experiments/rev_s{42,13,77}/ (first batch) and experiments/b2_p{1..5}/
(second batch, pulled from the Hub with research/runpod/pull_from_hf.sh), and
writes research/output/batch2_runs.md and batch2_runs.json:

  1  Formulation over five seeds (42, 13, 77, 101, 202): shared encoder J,
     separate encoders on all rows F3, and the factorized cascade D, each free
     (argmax per task) and projected onto the permitted label combinations
     where that applies. J -> F3 isolates separate encoders; F3 -> D isolates
     conditional training with cascade decoding.
  2  The factorized cascade under the submitted recipe (Dsub) against the
     submitted recipe's shared encoder (C), RoBERTa, seeds 42, 13 and 77,
     same seed against same seed; and D against Dsub (the recipe's effect).
  3  Three-backbone Dsub (per-task probabilities averaged over RoBERTa,
     MacBERT and DeBERTa, seed 42, then the cascade) against the submitted
     three-backbone ensemble.

  4  Further checks for the paper: the submitted recipe's shared encoder C
     projected onto permitted combinations; the gold-parent oracle on the
     factorized cascade, where upstream predictions really decide downstream
     ones; how often the submitted system's false substantive downstream
     predictions coincide with a promise-status error; and the Table 10
     threshold-tuning comparisons, so every interval in the paper comes from
     one bootstrap implementation.

Scoring, bootstrap and decoding are those of script 56, imported from it.

    uv run --no-project --with numpy --with torch python research/scripts/57_batch2_runs.py
"""
import glob
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "rev56", os.path.join(HERE, "56_revision_runs.py"))
rev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rev)

EXP, OUT, SUBS, FIELDS, SHORT = rev.EXP, rev.OUT, rev.SUBS, rev.FIELDS, rev.SHORT
SEEDS5 = [42, 13, 77, 101, 202]
SEEDS3 = [42, 13, 77]
# Label order of script 13's cascade heads
CASCADE = {
    "promise_status": ["No", "Yes"],
    "evidence_status": ["No", "Yes"],
    "verification_timeline": ["already", "within_2_years", "between_2_and_5_years",
                              "more_than_5_years"],
    "evidence_quality": ["Not Clear", "Clear"],
}


def find(name):
    """The one file called name under experiments/."""
    hits = glob.glob(os.path.join(EXP, "**", name), recursive=True)
    hits = [h for h in hits if "smoke" not in h]
    assert len(hits) == 1, (name, hits)
    return hits[0]


def cascade_probs(path):
    z = np.load(path)
    return list(z["te_ids"]), {f: z["test_" + f] for f in FIELDS}, {
        f: z["epochs_" + f] for f in FIELDS if "epochs_" + f in z.files}


def cascade_decode(ids, p):
    """Script 13's composition: predicted upstream labels gate the rest."""
    out = {}
    for n, rid in enumerate(ids):
        lab = {f: CASCADE[f][int(p[f][n].argmax())] for f in FIELDS}
        if lab["promise_status"] == "No":
            row = {"promise_status": "No", "evidence_status": "N/A",
                   "evidence_quality": "N/A", "verification_timeline": "N/A"}
        else:
            row = {"promise_status": "Yes", "evidence_status": lab["evidence_status"],
                   "verification_timeline": lab["verification_timeline"],
                   "evidence_quality": (lab["evidence_quality"]
                                        if lab["evidence_status"] == "Yes" else "N/A")}
        out[rid] = row
    return out


def project(ids, labels, avg):
    """Script 14's projection, for probabilities with any label order."""
    out = {}
    for n, rid in enumerate(ids):
        p = {f: avg[f][n] for f in FIELDS}
        row = {f: labels[f][int(p[f].argmax())] for f in FIELDS}

        def best_non_na(f):
            return next(labels[f][o] for o in np.argsort(-p[f]) if labels[f][o] != "N/A")
        if row["promise_status"] == "No":
            row.update({f: "N/A" for f in FIELDS[1:]})
        else:
            if row["verification_timeline"] == "N/A":
                row["verification_timeline"] = best_non_na("verification_timeline")
            if row["evidence_status"] == "N/A":
                row["evidence_status"] = "Yes"
        if row["evidence_status"] != "Yes":
            row["evidence_quality"] = "N/A"
        elif row["evidence_quality"] == "N/A":
            row["evidence_quality"] = best_non_na("evidence_quality")
        out[rid] = row
    return out


def cascade_oracle(ids, p, gold, level):
    """The cascade with gold upstream labels: level "PS" replaces the promise
    decision, level "ES" replaces promise and evidence decisions."""
    out = {}
    for n, rid in enumerate(ids):
        lab = {f: CASCADE[f][int(p[f][n].argmax())] for f in FIELDS}
        ps = gold[rid]["promise_status"]
        if ps == "No":
            out[rid] = {"promise_status": "No", "evidence_status": "N/A",
                        "evidence_quality": "N/A", "verification_timeline": "N/A"}
            continue
        es = gold[rid]["evidence_status"] if level == "ES" else lab["evidence_status"]
        out[rid] = {"promise_status": "Yes", "evidence_status": es,
                    "verification_timeline": lab["verification_timeline"],
                    "evidence_quality": lab["evidence_quality"] if es == "Yes" else "N/A"}
    return out


def main():
    gold = rev.load_csv(rev.GOLD)
    ids = sorted(gold)
    S = rev.Scorer(gold, ids)
    R = {}
    L = []
    A = L.append
    cols = ["overall", "PS", "ES", "EQ", "VT"]
    A("# Second batch of revision runs")
    A("")
    A("Generated by `research/scripts/57_batch2_runs.py` from `experiments/rev_s*/` "
      "and `experiments/b2_p*/` (RunPod, RTX 4090), against the public gold labels. "
      "Overall = unweighted mean of the four task Macro-F1 scores, each over the "
      "task's full label set. `a ± b` is the mean and sample standard deviation "
      "over initialisation seeds; folds use split seed 42 everywhere. Intervals "
      "are 95%% paired bootstrap intervals over the 2,000 test instances (%d "
      "resamples, seed %d, shared with script 56); for differences of seed means "
      "each resample averages the per-seed differences, so they cover test-set "
      "sampling only." % (rev.BOOT, rev.BOOT_SEED))
    A("")

    sys_ = {}
    epochs = {}
    for s in SEEDS5:
        sys_[("J free", s)], sys_[("J proj", s)] = rev.j_preds(
            find("joint_multitask_probs_J_s%d.npz" % s))
        sys_[("F3 free", s)], sys_[("F3 proj", s)] = rev.j_preds(
            find("dedicated_heads_probs_F3_s%d.npz" % s))
        te, p, _ = cascade_probs(find("dedicated_heads_probs_D_s%d.npz" % s))
        sys_[("D", s)] = cascade_decode(te, p)
    dsub = {}
    for bb, seeds in [("roberta", SEEDS3), ("macbert", [42]), ("deberta", [42])]:
        for s in seeds:
            te, p, ep = cascade_probs(find("dedicated_heads_probs_Dsub_%s_s%d.npz" % (bb, s)))
            dsub[(bb, s)] = (te, p)
            epochs[(bb, s)] = ep
            sys_[("Dsub " + bb, s)] = cascade_decode(te, p)
    te_ids, labels, _ = rev.ckpt_probs(os.path.join(EXP, "rev_s42", "C_test_probs.pt"))
    for s in SEEDS3:
        _, _, members = rev.ckpt_probs(os.path.join(EXP, "rev_s%d" % s, "C_test_probs.pt"))
        sys_[("C", s)] = rev.argmax_preds(te_ids, labels, members)
    sys_[("submitted 3-backbone", 0)] = rev.load_csv(os.path.join(SUBS, "ens_3way_raw.csv"))
    sys_[("submitted RoBERTa", 0)] = rev.load_csv(
        os.path.join(SUBS, "roberta_large_cv5_ensemble.csv"))
    te0 = dsub[("roberta", 42)][0]
    assert all(dsub[(b, 42)][0] == te0 for b in ["macbert", "deberta"])
    avg = {f: np.mean([dsub[(b, 42)][1][f] for b in ["roberta", "macbert", "deberta"]],
                      axis=0) for f in FIELDS}
    sys_[("Dsub 3-backbone", 42)] = cascade_decode(te0, avg)
    avg2 = {f: np.mean([dsub[(b, 42)][1][f] for b in ["roberta", "macbert"]], axis=0)
            for f in FIELDS}
    sys_[("Dsub RoBERTa+MacBERT", 42)] = cascade_decode(te0, avg2)

    enc = {k: S.enc(v) for k, v in sys_.items()}
    sc = {k: S.scores(v) for k, v in enc.items()}
    bt = {k: S.boot(v) for k, v in enc.items()}
    R["scores"] = {"%s|%s" % k: v for k, v in sc.items()}

    def table(names, seeds):
        A(rev.row("system", cols + ["exact", "SCR"]))
        A("|---|" + "---:|" * (len(cols) + 2))
        for name in names:
            ss = [s for s in seeds if (name, s) in sc]
            cells = [rev.ms([sc[(name, s)][c] for s in ss]) for c in cols]
            cells += [rev.ms([sc[(name, s)]["exact"] for s in ss]),
                      "%.1f%%" % (100 * np.mean([rev.scr(sys_[(name, s)], ids) for s in ss]))]
            A(rev.row(name + ("" if len(ss) > 1 else " (seed %s)" % ss[0]
                              if ss[0] else ""), cells))
        A("")

    def delta(a, b, seeds_a, seeds_b=None):
        seeds_b = seeds_b or seeds_a
        point = np.mean([sc[(a, x)]["overall"] - sc[(b, y)]["overall"]
                         for x, y in zip(seeds_a, seeds_b)])
        dist = np.mean([bt[(a, x)] - bt[(b, y)] for x, y in zip(seeds_a, seeds_b)], axis=0)
        per = {c: float(np.mean([sc[(a, x)][c] - sc[(b, y)][c]
                                 for x, y in zip(seeds_a, seeds_b)])) for c in cols[1:]}
        return float(point), rev.ci(dist), per

    def delta_table(rows):
        A(rev.row("comparison", ["Δ overall", "95% CI", "ΔPS", "ΔES", "ΔEQ", "ΔVT"]))
        A("|---|---:|---:|---:|---:|---:|---:|")
        out = {}
        for lab, a, b, sa, sb in rows:
            p, (lo, hi), per = delta(a, b, sa, sb)
            A(rev.row(lab, ["%+.4f" % p, "[%+.4f, %+.4f]" % (lo, hi)]
                      + ["%+.4f" % per[c] for c in cols[1:]]))
            out[lab] = {"delta": p, "ci": [lo, hi], **per}
        A("")
        return out

    # ------------------------------------------------ 1 formulation, five seeds
    A("## 1. Formulation over five seeds")
    A("")
    A("All RoBERTa-wwm-ext-large, 5-fold CV on train+val, 15 epochs, OneCycle "
      "lr 1e-5, last epoch, test probabilities averaged over the fold models. "
      "J: shared encoder, four heads (script 14). F3: one encoder per task, every "
      "row, N/A as a class (script 13 `--formulation full`, J's folds). D: one "
      "encoder per task trained on the applicable subset, cascade decoding "
      "(script 13). Projection is script 14's rule for both J and F3.")
    A("")
    table(["J free", "J proj", "F3 free", "F3 proj", "D"], SEEDS5)
    A("Per seed, overall:")
    A("")
    A(rev.row("seed", ["J proj", "F3 proj", "D", "F3 proj − J proj", "D − F3 proj",
                       "D − J proj"]))
    A("|---|---:|---:|---:|---:|---:|---:|")
    for s in SEEDS5:
        j, f3, d = (sc[(n, s)]["overall"] for n in ["J proj", "F3 proj", "D"])
        A(rev.row(str(s), ["%.4f" % j, "%.4f" % f3, "%.4f" % d, "%+.4f" % (f3 - j),
                           "%+.4f" % (d - f3), "%+.4f" % (d - j)]))
    A("")
    A("Differences of five-seed means:")
    A("")
    R["formulation"] = delta_table([
        ("separate encoders: F3 proj − J proj", "F3 proj", "J proj", SEEDS5, None),
        ("separate encoders: F3 free − J free", "F3 free", "J free", SEEDS5, None),
        ("conditional training + cascade: D − F3 proj", "D", "F3 proj", SEEDS5, None),
        ("total: D − J proj", "D", "J proj", SEEDS5, None),
        ("total: D − J free", "D", "J free", SEEDS5, None),
        ("projection: F3 proj − F3 free", "F3 proj", "F3 free", SEEDS5, None),
        ("projection: J proj − J free", "J proj", "J free", SEEDS5, None),
        ("first three seeds only: D − J proj", "D", "J proj", SEEDS3, None),
        ("new seeds only: D − J proj", "D", "J proj", [101, 202], None),
    ])

    # ------------------------------------------------ 2 submitted recipe
    A("## 2. Factorized cascade under the submitted recipe (RoBERTa)")
    A("")
    A("Dsub: script 13 `--recipe submitted` (pooled output + dropout + linear "
      "head, AdamW lr 4e-5, linear warmup 10%, gradient clipping 1.0, fp16, "
      "15 epochs, per task and fold the epoch with the best held-out fold "
      "Macro-F1). C: the submitted recipe's shared encoder (train_baseline.py). "
      "Same initialisation seed on both sides.")
    A("")
    table(["C", "Dsub roberta", "D"], SEEDS3)
    A("Per seed, overall:")
    A("")
    A(rev.row("seed", ["C", "Dsub", "Dsub − C", "95% CI"]))
    A("|---|---:|---:|---:|---:|")
    for s in SEEDS3:
        a, b = sc[("Dsub roberta", s)]["overall"], sc[("C", s)]["overall"]
        A(rev.row(str(s), ["%.4f" % b, "%.4f" % a, "%+.4f" % (a - b),
                           "[%+.4f, %+.4f]" % rev.ci(bt[("Dsub roberta", s)] - bt[("C", s)])]))
    A("")
    R["recipe"] = delta_table([
        ("Dsub − C (same recipe)", "Dsub roberta", "C", SEEDS3, None),
        ("Dsub − D (recipe effect on the cascade)", "Dsub roberta", "D", SEEDS3, None),
        ("C − J proj (recipe effect on the shared encoder)", "C", "J proj", SEEDS3, None),
        ("C − J free", "C", "J free", SEEDS3, None),
    ])
    A("Selected epochs (median over folds; RoBERTa per seed, then MacBERT and "
      "DeBERTa seed 42):")
    A("")
    A(rev.row("run", [SHORT[f] for f in FIELDS]))
    A("|---|---:|---:|---:|---:|")
    for k in [("roberta", s) for s in SEEDS3] + [("macbert", 42), ("deberta", 42)]:
        A(rev.row("%s s%d" % k, ["%g (%s)" % (np.median(epochs[k][f]),
                                              " ".join(map(str, epochs[k][f])))
                                 for f in FIELDS]))
    A("")

    # ------------------------------------------------ 3 three backbones
    A("## 3. Three-backbone factorized ensemble")
    A("")
    A("Per-task test probabilities of the Dsub runs (seed 42) averaged over "
      "backbones, then the cascade. The submitted system averages 15 shared-encoder "
      "checkpoints; the factorized ensemble has four encoders per fold model, 60 in "
      "all.")
    A("")
    table(["submitted RoBERTa", "submitted 3-backbone"], [0])
    table(["Dsub roberta", "Dsub macbert", "Dsub deberta", "Dsub RoBERTa+MacBERT",
           "Dsub 3-backbone"], [42])
    R["ensemble"] = delta_table([
        ("Dsub 3-backbone − submitted 3-backbone", "Dsub 3-backbone",
         "submitted 3-backbone", [42], [0]),
        ("Dsub 3-backbone − Dsub RoBERTa", "Dsub 3-backbone", "Dsub roberta", [42], None),
        ("Dsub RoBERTa+MacBERT − Dsub RoBERTa", "Dsub RoBERTa+MacBERT", "Dsub roberta",
         [42], None),
        ("submitted 3-backbone − submitted RoBERTa", "submitted 3-backbone",
         "submitted RoBERTa", [0], None),
        ("Dsub RoBERTa − submitted RoBERTa", "Dsub roberta", "submitted RoBERTa",
         [42], [0]),
    ])

    # ------------------------------------------------ 4 further checks
    A("## 4. Further checks")
    A("")
    A("### 4a. Submitted recipe's shared encoder, projected")
    A("")
    for s in SEEDS3:
        _, _, members = rev.ckpt_probs(os.path.join(EXP, "rev_s%d" % s, "C_test_probs.pt"))
        avg_c = {f: np.mean([m[f] for m in members], axis=0) for f in FIELDS}
        sys_[("C proj", s)] = project(te_ids, labels, avg_c)
        enc[("C proj", s)] = S.enc(sys_[("C proj", s)])
        sc[("C proj", s)] = S.scores(enc[("C proj", s)])
        bt[("C proj", s)] = S.boot(enc[("C proj", s)])
    table(["C", "C proj", "Dsub roberta"], SEEDS3)
    R["c_proj"] = delta_table([
        ("C proj − C", "C proj", "C", SEEDS3, None),
        ("Dsub − C proj", "Dsub roberta", "C proj", SEEDS3, None),
    ])

    A("### 4b. Gold-parent oracle on the factorized cascade")
    A("")
    A("The cascade decodes downstream fields from the predicted parent, so "
      "replacing the parent with its gold label measures propagation directly. "
      "PS: gold promise status; ES: gold promise and evidence status. Gains in "
      "task Macro-F1, mean over seeds.")
    A("")
    A(rev.row("model", ["seeds", "PS gold: ΔES", "PS gold: ΔVT", "PS gold: ΔEQ",
                        "ES gold: ΔEQ"]))
    A("|---|---|---:|---:|---:|---:|")
    R["cascade_oracle"] = {}
    for name, keyf, seeds in [("D (common schedule)", lambda s: "D_s%d" % s, SEEDS5),
                              ("Dsub RoBERTa (submitted recipe)",
                               lambda s: "Dsub_roberta_s%d" % s, SEEDS3)]:
        g = {"ES": [], "VT": [], "EQ": [], "EQ2": []}
        for s in seeds:
            te, p, _ = cascade_probs(find("dedicated_heads_probs_%s.npz" % keyf(s)))
            base = S.scores(S.enc(cascade_decode(te, p)))
            o1 = S.scores(S.enc(cascade_oracle(te, p, gold, "PS")))
            o2 = S.scores(S.enc(cascade_oracle(te, p, gold, "ES")))
            g["ES"].append(o1["ES"] - base["ES"])
            g["VT"].append(o1["VT"] - base["VT"])
            g["EQ"].append(o1["EQ"] - base["EQ"])
            g["EQ2"].append(o2["EQ"] - base["EQ"])
        A(rev.row(name, [" ".join(map(str, seeds))]
                  + ["%+.4f" % np.mean(g[k]) for k in ["ES", "VT", "EQ", "EQ2"]]))
        R["cascade_oracle"][name] = {k: float(np.mean(v)) for k, v in g.items()}
    A("")

    A("### 4c. Submitted system: do false substantive downstream predictions "
      "coincide with a promise-status error?")
    A("")
    sub = sys_[("submitted 3-backbone", 0)]
    R["coincide"] = {}
    for f in ["evidence_status", "verification_timeline"]:
        fs = [i for i in ids if gold[i][f] == "N/A" and sub[i][f] != "N/A"]
        both = sum(sub[i]["promise_status"] == "Yes" for i in fs)
        fn = [i for i in ids if gold[i][f] != "N/A" and sub[i][f] == "N/A"]
        both_n = sum(sub[i]["promise_status"] == "No" for i in fn)
        A("- %s: %d false substantive, of which %d with promise predicted Yes "
          "(%.0f%%); %d false N/A, of which %d with promise predicted No (%.0f%%)."
          % (SHORT[f], len(fs), both, 100 * both / len(fs), len(fn), both_n,
             100 * both_n / max(1, len(fn))))
        R["coincide"][SHORT[f]] = [len(fs), both, len(fn), both_n]
    f = "evidence_quality"
    fs = [i for i in ids if gold[i][f] == "N/A" and sub[i][f] != "N/A"]
    both = sum(sub[i]["evidence_status"] == "Yes" for i in fs)
    A("- EQ: %d false substantive, of which %d with evidence predicted Yes (%.0f%%)."
      % (len(fs), both, 100 * both / len(fs)))
    R["coincide"]["EQ"] = [len(fs), both]
    A("")

    A("### 4d. Threshold tuning (Table 10), same bootstrap as above")
    A("")
    for k, fn_ in [("submitted 3-backbone tuned", "ens_3way_tuned.csv"),
                   ("submitted RoBERTa tuned", "roberta_large_cv5_ensemble_tuned.csv")]:
        sys_[(k, 0)] = rev.load_csv(os.path.join(SUBS, fn_))
        enc[(k, 0)] = S.enc(sys_[(k, 0)])
        sc[(k, 0)] = S.scores(enc[(k, 0)])
        bt[(k, 0)] = S.boot(enc[(k, 0)])
    R["tuning"] = delta_table([
        ("tuning, three backbones", "submitted 3-backbone tuned", "submitted 3-backbone", [0], None),
        ("tuning, RoBERTa only", "submitted RoBERTa tuned", "submitted RoBERTa", [0], None),
        ("three backbones − RoBERTa", "submitted 3-backbone", "submitted RoBERTa", [0], None),
    ])

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "batch2_runs.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "batch2_runs.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
