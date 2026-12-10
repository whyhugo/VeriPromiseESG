"""Analysis of the third batch of revision runs (batch 3 of research/paper/EXPERIMENT_LOG.md).

Every run here was trained on RTX 4090 GPUs (RunPod) under the main recipe,
with train_baseline.py's folds (stratified by evidence_status, split seed 42).
Reads experiments/b3_p{1..12}/ (pulled with research/runpod/pull_from_hf.sh)
and writes research/output/batch3_runs.md and batch3_runs.json:

  1  The system: the three-backbone ensemble (RoBERTa, MacBERT and DeBERTa,
     five fold models each, 15 checkpoints) for seeds 42, 13 and 77, and the
     same against the TITAN RTX ensemble of the original submission.
  2  Single-backbone cross-validation and test scores over seeds (RoBERTa and
     MacBERT five seeds, DeBERTa three), and run-to-run variation: RoBERTa
     seed 42 trained three times with the same command.
  3  Formulation over five seeds, all under the main recipe: shared encoder C,
     separate encoders on all rows Fm, factorized cascade Dm; free argmax and
     projection where that applies. C -> Fm isolates separate encoders,
     Fm -> Dm conditional training with cascaded decoding.
  4  Factorized ensembles over backbones against the shared-encoder ones.
  5  Errors along the label hierarchy of the system: gate and content errors,
     gold-parent oracles, coincidence with the parent's errors, the evidence
     quality confusion matrix, the timeline boundary; and the gold-parent
     oracle on the factorized cascade.
  6  Ensembles with the same number of members: seeds against backbones.
  7  Complementarity on out-of-fold probabilities.
  8  Post-hoc threshold tuning fitted on out-of-fold probabilities, for the
     three-backbone ensemble of each seed and for RoBERTa alone.

Scoring, bootstrap and decoding are those of scripts 56 and 57, imported.

    uv run --no-project --with numpy --with torch python research/scripts/58_batch3_runs.py
"""
import glob
import importlib.util
import json
import os
from itertools import combinations

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rev = _load("rev56", "56_revision_runs.py")
b2 = _load("b2_57", "57_batch2_runs.py")

EXP, OUT, SUBS, FIELDS, SHORT = rev.EXP, rev.OUT, rev.SUBS, rev.FIELDS, rev.SHORT
SEEDS5 = [42, 13, 77, 101, 202]
SEEDS3 = [42, 13, 77]
BB = ["roberta", "macbert", "deberta"]
BB_NAME = {"roberta": "RoBERTa", "macbert": "MacBERT", "deberta": "DeBERTa"}
C_SEEDS = {"roberta": SEEDS5, "macbert": SEEDS5, "deberta": SEEDS3}
# Part 12 repeats part 7's RoBERTa seed 42 with the same command.
REPEAT = "b3_p12"
COLS = ["overall", "PS", "ES", "EQ", "VT"]


def b3(pattern):
    """The one batch-3 file matching pattern, outside the repeat part."""
    hits = [h for h in glob.glob(os.path.join(EXP, "b3_p*", pattern))
            if os.sep + REPEAT + os.sep not in h]
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


class Run:
    """One train_baseline.py run: five fold models, test and out-of-fold
    probabilities per checkpoint (predict_test.py --save-probs)."""

    def __init__(self, path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.ids = [str(i) for i in d["ids"]]
        self.labels = {f: list(v) for f, v in d["labels"].items()}
        cks = sorted(d["probs"])
        assert len(cks) == 5 and sorted(d["oof"]) == cks, path
        self.members = [{f: d["probs"][c][f].float().numpy() for f in FIELDS} for c in cks]
        oid, op = [], {f: [] for f in FIELDS}
        for c in cks:
            oid += [str(i) for i in d["oof"][c]["ids"]]
            for f in FIELDS:
                op[f].append(d["oof"][c]["probs"][f].float().numpy())
        order = np.argsort(oid)
        self.oof_ids = [oid[i] for i in order]
        self.oof = {f: np.concatenate(op[f])[order] for f in FIELDS}
        self.dir = os.path.join(rev.ROOT, os.path.dirname(os.path.dirname(cks[0])))


def avg(dicts):
    return {f: np.mean([d[f] for d in dicts], axis=0) for f in FIELDS}


def decode(ids, labels, p, bias=None):
    bias = bias or {}
    out = {}
    lp = {f: np.log(np.clip(p[f], 1e-12, None)) + bias.get(f, 0.0) for f in FIELDS}
    for n, rid in enumerate(ids):
        out[rid] = {f: labels[f][int(lp[f][n].argmax())] for f in FIELDS}
    return out


def macro_codes(g, p, k):
    conf = np.bincount(g * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(conf)
    return float(np.mean(2 * tp / np.maximum(conf.sum(0) + conf.sum(1), 1)))


def weighted_f1(S, e):
    """Support-weighted F1 per task, averaged over the four tasks."""
    out = []
    for f in FIELDS:
        k = len(S.labels[f])
        conf = np.bincount(S.g[f] * k + e[f], minlength=k * k).reshape(k, k)
        tp = np.diag(conf)
        f1 = 2 * tp / np.maximum(conf.sum(0) + conf.sum(1), 1)
        out.append(float(np.sum(f1 * conf.sum(1)) / conf.sum()))
    return float(np.mean(out))


def tune(oof_p, oof_gold, labels):
    """scripts/tune_thresholds.py: per task, coordinate ascent over additive
    log-space class biases in -3.0 .. +3.0 (step 0.1), four passes, maximizing
    the task's Macro-F1 over all its classes."""
    cands = np.round(np.arange(-30, 31) * 0.1, 1)
    bias = {}
    for f in FIELDS:
        lab = labels[f]
        k = len(lab)
        g = np.array([lab.index(v) for v in oof_gold[f]])
        lp = np.log(np.clip(oof_p[f], 1e-12, None))
        b = np.zeros(k)
        best = macro_codes(g, lp.argmax(1), k)
        for _ in range(4):
            for c in range(k):
                bc = b[c]
                for v in cands:
                    t = b.copy()
                    t[c] = v
                    s = macro_codes(g, (lp + t).argmax(1), k)
                    if s > best:
                        best, bc = s, v
                b[c] = bc
        bias[f] = b
    return bias


def oof_scores(gold, pred, ids):
    per = {}
    for f in FIELDS:
        lab = sorted(set(rev.J_LABELS[f]))
        g = np.array([lab.index(gold[i][f]) for i in ids])
        p = np.array([lab.index(pred[i][f]) for i in ids])
        per[SHORT[f]] = macro_codes(g, p, len(lab))
    return {"overall": float(np.mean(list(per.values()))), **per}


def main():
    gold = rev.load_csv(rev.GOLD)
    ids = sorted(gold)
    S = rev.Scorer(gold, ids)
    R = {}
    L = []
    A = L.append

    # ------------------------------------------------ load
    C = {(bb, s): Run(b3("C_%s_s%d_test_probs.pt" % (bb, s)))
         for bb in BB for s in C_SEEDS[bb]}
    C[("roberta repeat", 42)] = Run(os.path.join(EXP, REPEAT, "C_roberta_s42_test_probs.pt"))
    te, labels = C[("roberta", 42)].ids, C[("roberta", 42)].labels
    assert sorted(te) == ids
    for r in C.values():
        assert r.ids == te and r.labels == labels
    oid = C[("roberta", 42)].oof_ids
    assert all(r.oof_ids == oid for r in C.values())
    # Out-of-fold gold from the runs' own validation files
    ogold, _ = rev.oof(C[("roberta", 42)].dir)
    assert sorted(ogold) == oid
    ogold_f = {f: [ogold[i][f] for i in oid] for f in FIELDS}
    # Check: the saved out-of-fold probabilities reproduce the labels the runs
    # wrote at training time.
    agree = {}
    for k, r in C.items():
        _, pv = rev.oof(r.dir)
        dec = decode(oid, labels, r.oof)
        agree[k] = np.mean([dec[i][f] == pv[i][f] for i in oid for f in FIELDS])
    R["oof_label_agreement_min"] = float(min(agree.values()))

    sys_, enc, sc, bt = {}, {}, {}, {}

    def add(key, pred):
        sys_[key] = pred
        enc[key] = S.enc(pred)
        sc[key] = S.scores(enc[key])
        sc[key]["weighted"] = weighted_f1(S, enc[key])
        bt[key] = S.boot(enc[key])

    for (bb, s), r in C.items():
        add(("C " + bb, s), decode(te, labels, avg(r.members)))
    for s in SEEDS3:
        add(("3bb", s), decode(te, labels, avg([m for bb in BB for m in C[(bb, s)].members])))
        add(("RoBERTa+MacBERT", s), decode(te, labels, avg(
            [m for bb in BB[:2] for m in C[(bb, s)].members])))
    add(("3bb x3 seeds", 0), decode(te, labels, avg(
        [m for bb in BB for s in SEEDS3 for m in C[(bb, s)].members])))
    add(("RoBERTa x3 seeds", 0), decode(te, labels, avg(
        [m for s in SEEDS3 for m in C[("roberta", s)].members])))
    add(("MacBERT x3 seeds", 0), decode(te, labels, avg(
        [m for s in SEEDS3 for m in C[("macbert", s)].members])))
    add(("RoBERTa x5 seeds", 0), decode(te, labels, avg(
        [m for s in SEEDS5 for m in C[("roberta", s)].members])))
    add(("TITAN 3bb", 0), rev.load_csv(os.path.join(SUBS, "ens_3way_raw.csv")))
    add(("TITAN RoBERTa", 0), rev.load_csv(os.path.join(SUBS, "roberta_large_cv5_ensemble.csv")))
    _, _, m1 = rev.ckpt_probs(os.path.join(EXP, "rev_s42", "C_test_probs.pt"))
    add(("C roberta batch1", 42), rev.argmax_preds(te, labels, m1))

    def ms(key, seeds, c):
        return rev.ms([sc[(key, s)][c] for s in seeds])

    def delta(rows, header=True):
        if header:
            A(rev.row("comparison", ["Δ overall", "95% CI", "ΔPS", "ΔES", "ΔEQ", "ΔVT"]))
            A("|---|---:|---:|---:|---:|---:|---:|")
        out = {}
        for lab, a, b, sa, sb in rows:
            sb = sb or sa
            pt = float(np.mean([sc[(a, x)]["overall"] - sc[(b, y)]["overall"]
                                for x, y in zip(sa, sb)]))
            dist = np.mean([bt[(a, x)] - bt[(b, y)] for x, y in zip(sa, sb)], axis=0)
            lo, hi = rev.ci(dist)
            per = {c: float(np.mean([sc[(a, x)][c] - sc[(b, y)][c]
                                     for x, y in zip(sa, sb)])) for c in COLS[1:]}
            A(rev.row(lab, ["%+.4f" % pt, "[%+.4f, %+.4f]" % (lo, hi)]
                      + ["%+.4f" % per[c] for c in COLS[1:]]))
            out[lab] = {"delta": pt, "ci": [lo, hi], **per}
        A("")
        return out

    def table(names, extra=("micro", "weighted", "exact")):
        A(rev.row("system", ["seeds"] + COLS + list(extra) + ["SCR"]))
        A("|---|---|" + "---:|" * (len(COLS) + len(extra) + 1))
        for name, seeds in names:
            A(rev.row(name, [" ".join(map(str, seeds)) if seeds != [0] else "–"]
                      + [ms(name, seeds, c) for c in COLS + list(extra)]
                      + ["%.1f%%" % (100 * np.mean([rev.scr(sys_[(name, s)], ids)
                                                     for s in seeds]))]))
        A("")

    A("# Third batch of revision runs")
    A("")
    A("Generated by `research/scripts/58_batch3_runs.py` from `experiments/b3_p*/` "
      "(RunPod, RTX 4090, torch 2.8.0, transformers 4.57.6), against the public "
      "gold labels. Every run uses the main recipe and train_baseline.py's folds "
      "(stratified by evidence_status, split seed 42). Overall = unweighted mean "
      "of the four task Macro-F1 scores, each over the task's full label set; "
      "micro = mean task accuracy; weighted = mean support-weighted task F1. "
      "`a ± b` is the mean and sample standard deviation over initialisation "
      "seeds. Intervals are 95%% paired bootstrap intervals over the 2,000 test "
      "instances (%d resamples, seed %d, shared with scripts 56 and 57); for "
      "differences of seed means each resample averages the per-seed "
      "differences, so they cover test-set sampling only." % (rev.BOOT, rev.BOOT_SEED))
    A("")
    A("Check: the saved out-of-fold probabilities reproduce the labels each run "
      "wrote at training time for at least %.2f%% of (row, task) pairs."
      % (100 * R["oof_label_agreement_min"]))
    A("")

    # ------------------------------------------------ 1 the system
    A("## 1. The system: three-backbone ensemble, three seeds")
    A("")
    A("Each seed: RoBERTa, MacBERT and DeBERTa trained with that seed, five fold "
      "models each, test probabilities averaged over the 15 checkpoints, argmax. "
      "`3bb x3 seeds` pools all 45 checkpoints.")
    A("")
    table([("3bb", SEEDS3), ("C roberta", SEEDS3), ("C roberta", SEEDS5),
           ("3bb x3 seeds", [0]), ("TITAN 3bb", [0]), ("TITAN RoBERTa", [0])])
    A("Per seed:")
    A("")
    A(rev.row("seed", ["3bb overall", "RoBERTa overall", "3bb − RoBERTa", "95% CI"]))
    A("|---|---:|---:|---:|---:|")
    for s in SEEDS3:
        a, b = sc[("3bb", s)]["overall"], sc[("C roberta", s)]["overall"]
        A(rev.row(str(s), ["%.4f" % a, "%.4f" % b, "%+.4f" % (a - b),
                           "[%+.4f, %+.4f]" % rev.ci(bt[("3bb", s)] - bt[("C roberta", s)])]))
    A("")
    fw = {s: 0.20 * sc[("3bb", s)]["PS"] + 0.30 * sc[("3bb", s)]["ES"]
          + 0.35 * sc[("3bb", s)]["EQ"] + 0.15 * sc[("3bb", s)]["VT"] for s in SEEDS3}
    A("Field-weighted score (0.20 PS + 0.30 ES + 0.35 EQ + 0.15 VT) of the "
      "three-backbone ensemble: %s." % rev.ms(list(fw.values())))
    A("")
    R["field_weighted"] = fw
    R["system"] = {"3bb": {s: sc[("3bb", s)] for s in SEEDS3},
                   "roberta": {s: sc[("C roberta", s)] for s in SEEDS5},
                   "3bb_x3": sc[("3bb x3 seeds", 0)],
                   "titan_3bb": sc[("TITAN 3bb", 0)], "titan_roberta": sc[("TITAN RoBERTa", 0)]}
    R["system_deltas"] = delta([
        ("3bb − RoBERTa (same seed, 15 vs 5 members)", "3bb", "C roberta", SEEDS3, None),
        ("3bb seed 42, RTX 4090 − TITAN RTX", "3bb", "TITAN 3bb", [42], [0]),
        ("3bb seed mean − TITAN RTX", "3bb", "TITAN 3bb", SEEDS3, [0, 0, 0]),
        ("RoBERTa seed 42, RTX 4090 − TITAN RTX", "C roberta", "TITAN RoBERTa", [42], [0]),
        ("3bb x3 seeds (45) − 3bb one seed (15)", "3bb x3 seeds", "3bb", [0, 0, 0], SEEDS3),
    ])

    # ------------------------------------------------ 2 backbones and seeds
    A("## 2. Single backbones over seeds")
    A("")
    A("OOF: the five validation folds pooled (2,000 rows), scored like the test "
      "set. Fold sd: standard deviation of the overall score over the five "
      "folds, mean over seeds. Test: five-fold ensemble of one seed.")
    A("")
    A(rev.row("backbone", ["seeds", "OOF overall", "OOF PS", "OOF ES", "OOF EQ", "OOF VT",
                           "fold sd", "test overall"]))
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    R["cv"] = {}
    for bb in BB:
        rows = []
        fsd = []
        for s in C_SEEDS[bb]:
            g, p = rev.oof(C[(bb, s)].dir)
            rows.append(oof_scores(g, p, oid))
            folds = []
            for fp in sorted(glob.glob(os.path.join(C[(bb, s)].dir, "fold*",
                                                    "predictions_val.json"))):
                fr = json.load(open(fp, encoding="utf-8"))
                fi = [r["id"] for r in fr]
                folds.append(oof_scores(g, p, fi)["overall"])
            fsd.append(np.std(folds, ddof=1))
        A(rev.row(BB_NAME[bb], [" ".join(map(str, C_SEEDS[bb]))]
                  + [rev.ms([r[c] for r in rows]) for c in COLS]
                  + ["%.4f" % np.mean(fsd), ms("C " + bb, C_SEEDS[bb], "overall")]))
        R["cv"][bb] = {"oof": rows, "fold_sd": float(np.mean(fsd)),
                       "test": [sc[("C " + bb, s)] for s in C_SEEDS[bb]]}
    A("")
    R["backbone_deltas"] = delta([
        ("RoBERTa − MacBERT (test, seeds 42 13 77 101 202)", "C roberta", "C macbert",
         SEEDS5, None),
        ("RoBERTa − DeBERTa (test, seeds 42 13 77)", "C roberta", "C deberta", SEEDS3, None),
        ("MacBERT − DeBERTa (test, seeds 42 13 77)", "C macbert", "C deberta", SEEDS3, None),
    ])
    oof_d = {}
    for a, b, seeds in [("roberta", "macbert", SEEDS5), ("roberta", "deberta", SEEDS3),
                        ("macbert", "deberta", SEEDS3)]:
        ra = [r["overall"] for r in R["cv"][a]["oof"]][:len(seeds)]
        rb = [r["overall"] for r in R["cv"][b]["oof"]][:len(seeds)]
        oof_d["%s − %s" % (a, b)] = [float(x - y) for x, y in zip(ra, rb)]
    A("OOF overall differences per seed (same seed, same folds): " + "; ".join(
        "%s %s" % (k, " ".join("%+.4f" % x for x in v)) for k, v in oof_d.items()) + ".")
    A("")
    R["oof_backbone_diffs"] = oof_d

    A("### Same seed, same command, same GPU type")
    A("")
    A("RoBERTa seed 42 trained three times with the same command: part 7 and "
      "part 12 of batch 3 (same pod, same software), and batch 1 (another RTX "
      "4090 pod). Batch 1 saved no out-of-fold probabilities, so only test "
      "scores and the labels written at training time are compared.")
    A("")
    table([("C roberta", [42]), ("C roberta repeat", [42]), ("C roberta batch1", [42])],
          extra=("exact",))
    R["repeat"] = delta([
        ("repeat − original (same pod)", "C roberta repeat", "C roberta", [42], None),
        ("batch 1 − original", "C roberta batch1", "C roberta", [42], None),
    ])
    _, p_a = rev.oof(C[("roberta", 42)].dir)
    _, p_b = rev.oof(C[("roberta repeat", 42)].dir)
    _, p_c = rev.oof(rev.rev_dir(42, "C"))
    rep_dis = {SHORT[f]: float(np.mean([p_a[i][f] != p_b[i][f] for i in oid])) for f in FIELDS}
    b1_dis = {SHORT[f]: float(np.mean([p_a[i][f] != p_c[i][f] for i in oid])) for f in FIELDS}
    seed_dis = {}
    for f in FIELDS:
        pv = {s: rev.oof(C[("roberta", s)].dir)[1] for s in SEEDS3}
        seed_dis[SHORT[f]] = float(np.mean([np.mean([pv[x][i][f] != pv[y][i][f] for i in oid])
                                            for x, y in combinations(SEEDS3, 2)]))
    test_rep = {SHORT[f]: float(np.mean([sys_[("C roberta", 42)][i][f]
                                         != sys_[("C roberta repeat", 42)][i][f] for i in ids]))
                for f in FIELDS}
    A("OOF label disagreement, same seed, same pod: " + ", ".join(
        "%s %.1f%%" % (k, 100 * v) for k, v in rep_dis.items()) + ".")
    A("")
    A("OOF label disagreement, same seed, batch 1 against part 7: " + ", ".join(
        "%s %.1f%%" % (k, 100 * v) for k, v in b1_dis.items()) + ".")
    A("")
    A("OOF label disagreement between seeds 42, 13, 77 (mean over pairs): " + ", ".join(
        "%s %.1f%%" % (k, 100 * v) for k, v in seed_dis.items()) + ".")
    A("")
    A("Test label disagreement of the two same-pod five-fold ensembles: " + ", ".join(
        "%s %.1f%%" % (k, 100 * v) for k, v in test_rep.items()) + ".")
    A("")
    R["repeat_disagree"] = {"same_pod_oof": rep_dis, "batch1_oof": b1_dis,
                            "seeds_oof": seed_dis, "same_pod_test": test_rep}
    R["repeat_identical_weights"] = bool(rep_dis["PS"] == 0 and rep_dis["VT"] == 0)

    # ------------------------------------------------ 3 formulation
    epochs = {}
    for s in SEEDS5:
        r = C[("roberta", s)]
        pr = avg(r.members)
        add(("C free", s), sys_[("C roberta", s)])
        add(("C proj", s), b2.project(te, labels, pr))
        fr, fp = rev.j_preds(b3("Fm_s%d/dedicated_heads_probs_Fm_s%d.npz" % (s, s)))
        add(("Fm free", s), fr)
        add(("Fm proj", s), fp)
        t, p, ep = b2.cascade_probs(b3("Dm_roberta_s%d/dedicated_heads_probs_Dm_roberta_s%d.npz"
                                       % (s, s)))
        add(("Dm", s), b2.cascade_decode(t, p))
        epochs[("Dm", s)] = ep
        epochs[("Fm", s)] = b2.cascade_probs(
            b3("Fm_s%d/dedicated_heads_probs_Fm_s%d.npz" % (s, s)))[2]
    A("## 3. Formulation over five seeds, main recipe (RoBERTa)")
    A("")
    A("C: shared encoder, four heads over the full label sets (train_baseline.py), "
      "one epoch per fold chosen by the field-weighted selection criterion. "
      "Fm: one encoder per task, all 2,000 rows, full label sets (script 13 "
      "`--formulation full --recipe submitted`). Dm: one encoder per task on the "
      "applicable subset, cascaded decoding (script 13 `--recipe submitted`). "
      "Fm and Dm choose the epoch per task and fold by held-out task Macro-F1. "
      "All three: the same folds, seeds 42, 13, 77, 101, 202, test probabilities "
      "averaged over the five fold models. Projection: script 14's rule.")
    A("")
    table([(n, SEEDS5) for n in ["C free", "C proj", "Fm free", "Fm proj", "Dm"]],
          extra=("exact",))
    A("Per seed, overall:")
    A("")
    A(rev.row("seed", ["C free", "C proj", "Fm proj", "Dm", "Fm proj − C proj",
                       "Dm − Fm proj", "Dm − C free"]))
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in SEEDS5:
        v = [sc[(n, s)]["overall"] for n in ["C free", "C proj", "Fm proj", "Dm"]]
        A(rev.row(str(s), ["%.4f" % x for x in v]
                  + ["%+.4f" % (v[2] - v[1]), "%+.4f" % (v[3] - v[2]), "%+.4f" % (v[3] - v[0])]))
    A("")
    R["formulation_scores"] = {n: {s: sc[(n, s)] for s in SEEDS5}
                               for n in ["C free", "C proj", "Fm free", "Fm proj", "Dm"]}
    R["formulation"] = delta([
        ("separate encoders: Fm proj − C proj", "Fm proj", "C proj", SEEDS5, None),
        ("separate encoders: Fm free − C free", "Fm free", "C free", SEEDS5, None),
        ("conditional training + cascade: Dm − Fm proj", "Dm", "Fm proj", SEEDS5, None),
        ("total: Dm − C proj", "Dm", "C proj", SEEDS5, None),
        ("total: Dm − C free", "Dm", "C free", SEEDS5, None),
        ("projection: C proj − C free", "C proj", "C free", SEEDS5, None),
        ("projection: Fm proj − Fm free", "Fm proj", "Fm free", SEEDS5, None),
    ])
    A("Selected epochs, median over folds and seeds (C: one epoch for all tasks):")
    A("")
    c_ep = []
    for s in SEEDS5:
        for fp in sorted(glob.glob(os.path.join(C[("roberta", s)].dir, "fold*", "metrics.json"))):
            m = json.load(open(fp, encoding="utf-8"))
            c_ep.append(m.get("best_epoch", np.nan))
    A(rev.row("run", [SHORT[f] for f in FIELDS]))
    A("|---|---:|---:|---:|---:|")
    for n in ["Fm", "Dm"]:
        A(rev.row(n, ["%g" % np.median(np.concatenate([epochs[(n, s)][f] for s in SEEDS5]))
                      for f in FIELDS]))
    A(rev.row("C", ["%g" % np.nanmedian(np.array(c_ep, dtype=float))] * 4))
    A("")

    # ------------------------------------------------ 4 factorized ensembles
    dm = {}
    for bb, seeds in [("roberta", SEEDS5), ("macbert", SEEDS3), ("deberta", [42])]:
        for s in seeds:
            t, p, _ = b2.cascade_probs(b3("Dm_%s_s%d/dedicated_heads_probs_Dm_%s_s%d.npz"
                                          % (bb, s, bb, s)))
            assert t == C[("roberta", 42)].ids or sorted(t) == ids
            dm[(bb, s)] = (t, p)
            if bb != "roberta":
                add(("Dm " + bb, s), b2.cascade_decode(t, p))
    for s in SEEDS3:
        t = dm[("roberta", s)][0]
        assert dm[("macbert", s)][0] == t
        add(("Dm RoBERTa+MacBERT", s), b2.cascade_decode(
            t, avg([dm[(bb, s)][1] for bb in BB[:2]])))
    t = dm[("roberta", 42)][0]
    assert dm[("deberta", 42)][0] == t
    add(("Dm 3bb", 42), b2.cascade_decode(t, avg([dm[(bb, 42)][1] for bb in BB])))
    A("## 4. Factorized ensembles over backbones")
    A("")
    A("Per-task probabilities of the Dm runs averaged over backbones, then the "
      "cascade. Shared-encoder counterparts average the same backbones and seeds.")
    A("")
    table([("Dm", SEEDS3), ("Dm macbert", SEEDS3), ("Dm deberta", [42]),
           ("C macbert", SEEDS3), ("Dm RoBERTa+MacBERT", SEEDS3), ("RoBERTa+MacBERT", SEEDS3),
           ("Dm 3bb", [42]), ("3bb", [42])], extra=("exact",))
    R["factorized_ensembles"] = delta([
        ("Dm MacBERT − C MacBERT", "Dm macbert", "C macbert", SEEDS3, None),
        ("Dm DeBERTa − C DeBERTa (seed 42)", "Dm deberta", "C deberta", [42], None),
        ("Dm RoBERTa+MacBERT − C RoBERTa+MacBERT", "Dm RoBERTa+MacBERT", "RoBERTa+MacBERT",
         SEEDS3, None),
        ("Dm 3bb − C 3bb (seed 42)", "Dm 3bb", "3bb", [42], None),
    ])

    # ------------------------------------------------ 5 hierarchy
    A("## 5. Errors along the label hierarchy of the system")
    A("")
    A("The three-backbone ensemble of each seed. Gate errors: the task predicts "
      "N/A where gold is substantive (false N/A) or the reverse (false "
      "substantive); content errors: both substantive, wrong class. Oracle: rows "
      "whose gold parent is not Yes become N/A; rows the gold parent admits but "
      "the task predicted N/A stay N/A (leave) or get the task's majority "
      "substantive class (fill). Values per seed 42 / 13 / 77, then the mean.")
    A("")
    ES, EQ, VT, PS = "evidence_status", "evidence_quality", "verification_timeline", "promise_status"
    edges = [("PS → ES", PS, ES, "Yes"), ("PS → VT", PS, VT, "already"),
             ("PS → EQ", PS, EQ, None), ("ES → EQ", ES, EQ, "Clear")]

    def task_f1(pred, f):
        return S.scores(S.enc({i: {**{g: gold[i][g] for g in FIELDS}, f: pred[i][f]}
                               for i in ids}))[SHORT[f]]

    A(rev.row("edge", ["errors", "false N/A", "false substantive", "content", "Macro-F1",
                       "oracle leave gain", "oracle fill gain"]))
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    R["gate"] = {}
    for name, parent, child, major in edges:
        vals = {k: [] for k in ["err", "fna", "fsub", "cont", "f1", "leave", "fill"]}
        for s in SEEDS3:
            p = sys_[("3bb", s)]
            err = [i for i in ids if gold[i][child] != p[i][child]]
            fna = sum(p[i][child] == "N/A" for i in err)
            fsub = sum(gold[i][child] == "N/A" for i in err)
            base = task_f1(p, child)
            vals["err"].append(len(err))
            vals["fna"].append(fna)
            vals["fsub"].append(fsub)
            vals["cont"].append(len(err) - fna - fsub)
            vals["f1"].append(base)
            for fill, key in [("N/A", "leave"), (major, "fill")]:
                if fill is None:
                    vals[key].append(np.nan)
                    continue
                o = {}
                for i in ids:
                    q = p[i][child]
                    if gold[i][parent] != "Yes":
                        q = "N/A"
                    elif q == "N/A":
                        q = fill
                    o[i] = {child: q}
                vals[key].append(task_f1(o, child) - base)

        def cell(k, fmt):
            v = vals[k]
            if np.isnan(v[0]):
                return "–"
            mfmt = "%.0f" if fmt == "%d" else fmt  # %d would truncate the mean
            return " / ".join(fmt % x for x in v) + " (" + mfmt % np.mean(v) + ")"
        A(rev.row(name, [cell("err", "%d"), cell("fna", "%d"), cell("fsub", "%d"),
                         cell("cont", "%d"), cell("f1", "%.4f"), cell("leave", "%+.4f"),
                         cell("fill", "%+.4f")]))
        R["gate"][name] = {k: [float(x) for x in v] for k, v in vals.items()}
    A("")
    A("Coincidence with the parent's prediction:")
    A("")
    R["coincide"] = {}
    for s in SEEDS3:
        p = sys_[("3bb", s)]
        parts = []
        for child, parent in [(ES, PS), (VT, PS), (EQ, ES)]:
            fs = [i for i in ids if gold[i][child] == "N/A" and p[i][child] != "N/A"]
            both = sum(p[i][parent] == "Yes" for i in fs)
            parts.append("%s %d of %d" % (SHORT[child], both, len(fs)))
            R["coincide"].setdefault(SHORT[child], []).append([both, len(fs)])
        fp_na = sum(gold[i][ES] == "N/A" and p[i][ES] == "Yes" for i in ids)
        fp_no = sum(gold[i][ES] == "No" and p[i][ES] == "Yes" for i in ids)
        no_rec = (sum(gold[i][ES] == "No" and p[i][ES] == "No" for i in ids)
                  / sum(gold[i][ES] == "No" for i in ids))
        R["coincide"].setdefault("ES_yes_wrong", []).append([fp_na, fp_no, no_rec])
        A("- seed %d: false substantive with the parent predicted Yes: %s. Evidence "
          "predicted for %d rows whose gold ES is not Yes (%d no promise, %d promise "
          "without evidence); recall on ES = No %.3f."
          % (s, ", ".join(parts), fp_na + fp_no, fp_na, fp_no, no_rec))
    A("")
    eq_lab = ["Clear", "Not Clear", "Misleading", "N/A"]
    A("Evidence quality confusion (rows gold, columns predicted; seeds 42 / 13 / 77):")
    A("")
    A(rev.row("gold", eq_lab + ["recall"]))
    A("|---|---:|---:|---:|---:|---:|")
    R["eq_confusion"] = {}
    for gl in eq_lab:
        cells, rec = [], []
        for pl in eq_lab:
            v = [sum(gold[i][EQ] == gl and sys_[("3bb", s)][i][EQ] == pl for i in ids)
                 for s in SEEDS3]
            cells.append(" / ".join(map(str, v)))
            R["eq_confusion"]["%s|%s" % (gl, pl)] = v
        n = sum(gold[i][EQ] == gl for i in ids)
        rec = [sum(gold[i][EQ] == gl and sys_[("3bb", s)][i][EQ] == gl for i in ids) / n
               for s in SEEDS3]
        A(rev.row("%s (n=%d)" % (gl, n), cells + [" / ".join("%.3f" % x for x in rec)]))
    A("")
    vt_lab = rev.J_LABELS[VT]
    R["vt"] = []
    for s in SEEDS3:
        p = sys_[("3bb", s)]
        err = [i for i in ids if gold[i][VT] != p[i][VT]]
        a2b = sum(gold[i][VT] == "already" and p[i][VT] == "between_2_and_5_years" for i in err)
        b2a = sum(gold[i][VT] == "between_2_and_5_years" and p[i][VT] == "already" for i in err)
        g = np.array([vt_lab.index(gold[i][VT]) for i in ids])
        q = np.array([vt_lab.index(p[i][VT]) for i in ids])
        f1 = {}
        for c, lab in enumerate(vt_lab):
            tp = np.sum((g == c) & (q == c))
            f1[lab] = 2 * tp / max(np.sum(g == c) + np.sum(q == c), 1)
        R["vt"].append({"errors": len(err), "already_to_2_5": a2b, "2_5_to_already": b2a,
                        "f1": {k: float(v) for k, v in f1.items()}})
        A("- seed %d: VT errors %d, already → 2–5 years %d, 2–5 years → already %d; "
          "per-class F1 %s." % (s, len(err), a2b, b2a,
                                 ", ".join("%s %.3f" % (k, v) for k, v in f1.items())))
    A("")
    A("### Gold-parent oracle on the factorized cascade (Dm RoBERTa, five seeds)")
    A("")
    g = {"ES": [], "VT": [], "EQ": [], "EQ2": []}
    for s in SEEDS5:
        t, p = dm[("roberta", s)]
        base = S.scores(S.enc(b2.cascade_decode(t, p)))
        o1 = S.scores(S.enc(b2.cascade_oracle(t, p, gold, "PS")))
        o2 = S.scores(S.enc(b2.cascade_oracle(t, p, gold, "ES")))
        g["ES"].append(o1["ES"] - base["ES"])
        g["VT"].append(o1["VT"] - base["VT"])
        g["EQ"].append(o1["EQ"] - base["EQ"])
        g["EQ2"].append(o2["EQ"] - base["EQ"])
    A("Gold promise status: ΔES %+.4f, ΔVT %+.4f, ΔEQ %+.4f; gold promise and "
      "evidence status: ΔEQ %+.4f (means over seeds)."
      % tuple(np.mean(g[k]) for k in ["ES", "VT", "EQ", "EQ2"]))
    A("")
    R["cascade_oracle"] = {k: float(np.mean(v)) for k, v in g.items()}

    # ------------------------------------------------ 6 same member count
    A("## 6. Ensembles with the same number of members")
    A("")
    table([("C roberta", SEEDS3), ("RoBERTa x3 seeds", [0]), ("MacBERT x3 seeds", [0]),
           ("3bb", SEEDS3), ("RoBERTa x5 seeds", [0]), ("3bb x3 seeds", [0])],
          extra=("micro",))
    R["ensembles"] = delta([
        ("RoBERTa 3 seeds (15) − RoBERTa 1 seed (5)", "RoBERTa x3 seeds", "C roberta",
         [0, 0, 0], SEEDS3),
        ("3bb 1 seed (15) − RoBERTa 3 seeds (15)", "3bb", "RoBERTa x3 seeds", SEEDS3, [0, 0, 0]),
        ("3bb 1 seed (15) − MacBERT 3 seeds (15)", "3bb", "MacBERT x3 seeds", SEEDS3, [0, 0, 0]),
        ("RoBERTa 5 seeds (25) − RoBERTa 3 seeds (15)", "RoBERTa x5 seeds", "RoBERTa x3 seeds",
         [0], None),
        ("3bb 3 seeds (45) − RoBERTa 5 seeds (25)", "3bb x3 seeds", "RoBERTa x5 seeds", [0], None),
    ])

    # ------------------------------------------------ 7 complementarity
    A("## 7. Complementarity on out-of-fold probabilities")
    A("")
    A("Pooled out-of-fold predictions of the 2,000 merged rows. phi: correlation "
      "of two members' per-row error indicators; disagree: share of rows where "
      "their labels differ (both means over the three pairs); any correct: share "
      "of rows that at least one member labels correctly. Avg: Macro-F1 of the "
      "averaged out-of-fold probabilities against the mean and best member. "
      "Backbones: one group per seed 42, 13, 77, values averaged over the three "
      "groups. Seeds: seeds 42, 13, 77 of one backbone.")
    A("")
    lab_codes = {f: {l: n for n, l in enumerate(labels[f])} for f in FIELDS}
    gcode = {f: np.array([lab_codes[f][v] for v in ogold_f[f]]) for f in FIELDS}

    def group_stats(runs):
        st = {}
        for f in FIELDS:
            k = len(labels[f])
            pv = [r.oof[f].argmax(1) for r in runs]
            err = [(p != gcode[f]).astype(float) for p in pv]
            pairs = list(combinations(range(len(runs)), 2))
            single = [macro_codes(gcode[f], p, k) for p in pv]
            st[SHORT[f]] = {
                "phi": float(np.mean([np.corrcoef(err[a], err[b])[0, 1] for a, b in pairs])),
                "disagree": float(np.mean([np.mean(pv[a] != pv[b]) for a, b in pairs])),
                "any": float(1 - np.mean(np.prod(err, axis=0))),
                "single": single,
                "avg": macro_codes(gcode[f], np.mean([r.oof[f] for r in runs], 0).argmax(1), k)}
        st["overall"] = {
            "single_mean": float(np.mean([np.mean(st[SHORT[f]]["single"]) for f in FIELDS])),
            "single_best": float(max(np.mean([st[SHORT[f]]["single"][m] for f in FIELDS])
                                     for m in range(len(runs)))),
            "avg": float(np.mean([st[SHORT[f]]["avg"] for f in FIELDS]))}
        return st

    groups = {"backbones": [group_stats([C[(bb, s)] for bb in BB]) for s in SEEDS3],
              "RoBERTa seeds": [group_stats([C[("roberta", s)] for s in SEEDS3])],
              "MacBERT seeds": [group_stats([C[("macbert", s)] for s in SEEDS3])]}
    A(rev.row("group", ["task", "phi", "disagree", "any correct"]))
    A("|---|---|---:|---:|---:|")
    R["complementarity"] = {}
    for gname, sts in groups.items():
        R["complementarity"][gname] = {}
        for f in FIELDS:
            v = {k: float(np.mean([st[SHORT[f]][k] for st in sts]))
                 for k in ["phi", "disagree", "any"]}
            R["complementarity"][gname][SHORT[f]] = v
            A(rev.row(gname if f == FIELDS[0] else "", [SHORT[f], "%.2f" % v["phi"],
                                                        "%.1f%%" % (100 * v["disagree"]),
                                                        "%.3f" % v["any"]]))
        ov = {k: float(np.mean([st["overall"][k] for st in sts]))
              for k in ["single_mean", "single_best", "avg"]}
        R["complementarity"][gname]["overall"] = ov
    A("")
    A(rev.row("group", ["OOF overall: mean member", "best member", "average",
                        "average − best"]))
    A("|---|---:|---:|---:|---:|")
    for gname in groups:
        ov = R["complementarity"][gname]["overall"]
        A(rev.row(gname, ["%.4f" % ov["single_mean"], "%.4f" % ov["single_best"],
                          "%.4f" % ov["avg"], "%+.4f" % (ov["avg"] - ov["single_best"])]))
    A("")

    # ------------------------------------------------ 8 threshold tuning
    A("## 8. Threshold tuning on out-of-fold probabilities")
    A("")
    A("scripts/tune_thresholds.py's procedure, fitted on the pooled out-of-fold "
      "probabilities of the same checkpoints (averaged over backbones for the "
      "ensemble) and applied to the averaged test probabilities. OOF gains are "
      "in-sample.")
    A("")
    A(rev.row("system", ["seed", "OOF before", "OOF after", "test before", "test after",
                         "Δ test", "95% CI", "Δ micro", "Δ exact"]))
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    R["tuning"] = {}
    for name, members, seeds in [("3bb", lambda s: [C[(bb, s)] for bb in BB], SEEDS3),
                                 ("C roberta", lambda s: [C[("roberta", s)]], SEEDS5),
                                 ("C macbert", lambda s: [C[("macbert", s)]], SEEDS5),
                                 ("C deberta", lambda s: [C[("deberta", s)]], SEEDS3)]:
        R["tuning"][name] = {}
        for s in seeds:
            runs = members(s)
            op = avg([r.oof for r in runs])
            bias = tune(op, ogold_f, labels)
            ob = oof_scores(ogold, decode(oid, labels, op), oid)["overall"]
            oa = oof_scores(ogold, decode(oid, labels, op, bias), oid)["overall"]
            tp = avg([m for r in runs for m in r.members])
            add((name + " tuned", s), decode(te, labels, tp, bias))
            k0, k1 = (name, s), (name + " tuned", s)
            d = sc[k1]["overall"] - sc[k0]["overall"]
            lo, hi = rev.ci(bt[k1] - bt[k0])
            A(rev.row(name, [str(s), "%.4f" % ob, "%.4f" % oa, "%.4f" % sc[k0]["overall"],
                             "%.4f" % sc[k1]["overall"], "%+.4f" % d,
                             "[%+.4f, %+.4f]" % (lo, hi),
                             "%+.4f" % (sc[k1]["micro"] - sc[k0]["micro"]),
                             "%+.4f" % (sc[k1]["exact"] - sc[k0]["exact"])]))
            R["tuning"][name][s] = {"oof_before": ob, "oof_after": oa,
                                    "test_before": sc[k0]["overall"],
                                    "test_after": sc[k1]["overall"], "ci": [lo, hi],
                                    "d_micro": sc[k1]["micro"] - sc[k0]["micro"],
                                    "d_weighted": sc[k1]["weighted"] - sc[k0]["weighted"],
                                    "d_exact": sc[k1]["exact"] - sc[k0]["exact"],
                                    "bias": {f: bias[f].tolist() for f in FIELDS}}
    A("")
    R["tuning_means"] = delta([
        ("tuning, 3bb (mean over 3 seeds)", "3bb tuned", "3bb", SEEDS3, None),
        ("tuning, RoBERTa (mean over 5 seeds)", "C roberta tuned", "C roberta", SEEDS5, None),
        ("tuning, MacBERT (mean over 5 seeds)", "C macbert tuned", "C macbert", SEEDS5, None),
        ("tuning, DeBERTa (mean over 3 seeds)", "C deberta tuned", "C deberta", SEEDS3, None),
    ])
    table([("3bb tuned", SEEDS3), ("3bb", SEEDS3)])

    R["scores"] = {"%s|%s" % k: v for k, v in sc.items()}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "batch3_runs.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "batch3_runs.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist")
                  else float(o) if isinstance(o, np.generic) else str(o))
    print("\n".join(L))


if __name__ == "__main__":
    main()
