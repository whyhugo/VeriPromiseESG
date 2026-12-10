"""Analysis of the camera-ready revision runs (batch 1 of research/paper/EXPERIMENT_LOG.md).

Reads experiments/rev_s{42,13,77}/ (pulled from RunPod) and the original
competition runs in ../experiments/, scores everything against the public gold
labels, and writes research/output/revision_runs.md and revision_runs.json:

  1  Formulation (Table 5): shared encoder J (free and projected) against the
     factorized cascade D, three initialisation seeds, plus Jw (seed 42, task
     losses weighted by the competition field weights).
  2  Submitted recipe C over three seeds, and the rerun of seed 42 against the
     original TITAN RTX run.
  3  Same-member-count ensembles (R4): RoBERTa x 3 seeds against the submitted
     three-backbone ensemble, 15 checkpoints each.
  4  Ablation: A1 (official train only), one fold of C, A3 (all 2,000 rows,
     no folds), C (five-fold average).
  5  Complementarity on out-of-fold labels (R7): three backbones against three
     seeds of one backbone.

Overall Macro-F1 is the unweighted mean of the four task Macro-F1 scores, each
over the task's full label set (a class absent from both gold and prediction
scores 0), as in the paper, the training code and script 55. Paired bootstrap: 2,000 resamples of the 2,000 test instances, one
shared set of resamples for every comparison.

    uv run --no-project --with numpy --with torch python research/scripts/56_revision_runs.py
"""
import csv
import glob
import json
import os
from itertools import combinations

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.path.join(ROOT, "experiments")
ORIG = os.path.join(os.path.dirname(ROOT), "experiments")
GOLD = os.path.join(ROOT, "data", "veripromiseesgdataset", "vpesg4k_test_2000.csv")
SUBS = os.path.join(ROOT, "submissions")
OUT = os.path.join(ROOT, "research", "output")
SEEDS = [42, 13, 77]
BOOT, BOOT_SEED = 2000, 20261030

FIELDS = ["promise_status", "evidence_status", "evidence_quality",
          "verification_timeline"]
SHORT = dict(zip(FIELDS, ["PS", "ES", "EQ", "VT"]))
# Label order of scripts 13 and 14
J_LABELS = {
    "promise_status": ["No", "Yes"],
    "evidence_status": ["N/A", "No", "Yes"],
    "evidence_quality": ["N/A", "Not Clear", "Clear", "Misleading"],
    "verification_timeline": ["N/A", "already", "within_2_years",
                              "between_2_and_5_years", "more_than_5_years"],
}
ORIG_RUNS = {"RoBERTa": "20260617_080052_roberta_large_mergeval_cv5",
             "MacBERT": "20260617_191631_macbert_large_mergeval_cv5",
             "DeBERTa": "20260618_070628_deberta_v2_320m_mergeval_cv5"}


def na(v):
    v = (v or "").strip()
    return "N/A" if v in ("", "N/A") else v


def load_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return {r["id"]: {k: na(r.get(k)) for k in FIELDS} for r in csv.DictReader(f)}


# ---------------------------------------------------------------- scoring

class Scorer:
    """Encodes predictions as label codes so that point scores and paired
    bootstrap resamples share one implementation."""

    def __init__(self, gold, ids):
        self.ids = ids
        self.labels = {f: sorted({gold[i][f] for i in ids} | set(J_LABELS[f]))
                       for f in FIELDS}
        self.g = {f: self.code(f, [gold[i][f] for i in ids]) for f in FIELDS}
        rng = np.random.default_rng(BOOT_SEED)
        self.idx = rng.integers(0, len(ids), size=(BOOT, len(ids)))

    def code(self, f, vals):
        lab = self.labels[f]
        return np.array([lab.index(v) for v in vals])

    def enc(self, pred):
        return {f: self.code(f, [pred[i][f] for i in self.ids]) for f in FIELDS}

    @staticmethod
    def _macro(g, p, k, idx=None):
        """Macro-F1 over all k classes of the task. With idx (B, n), returns
        one value per resample."""
        if idx is None:
            idx = np.arange(len(g))[None, :]
        b = idx.shape[0]
        flat = (np.arange(b)[:, None] * k * k + g[idx] * k + p[idx]).ravel()
        conf = np.bincount(flat, minlength=b * k * k).reshape(b, k, k)
        tp = np.einsum("bii->bi", conf)
        gn, pn = conf.sum(2), conf.sum(1)
        f1 = 2 * tp / np.maximum(gn + pn, 1)
        return f1.sum(1) / k

    def scores(self, e):
        per = {f: float(self._macro(self.g[f], e[f], len(self.labels[f]))[0])
               for f in FIELDS}
        acc = np.mean([np.mean(self.g[f] == e[f]) for f in FIELDS])
        exact = np.mean(np.all([self.g[f] == e[f] for f in FIELDS], axis=0))
        return {"overall": float(np.mean(list(per.values()))), "micro": float(acc),
                "exact": float(exact), **{SHORT[f]: per[f] for f in FIELDS}}

    def boot(self, e):
        return np.mean([self._macro(self.g[f], e[f], len(self.labels[f]), self.idx)
                        for f in FIELDS], axis=0)


def ci(d):
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def consistent(r):
    if r["promise_status"] == "No":
        if any(r[f] != "N/A" for f in FIELDS[1:]):
            return False
    elif r["verification_timeline"] == "N/A" or r["evidence_status"] == "N/A":
        return False
    if r["evidence_status"] == "Yes":
        return r["evidence_quality"] != "N/A"
    return r["evidence_quality"] == "N/A"


def scr(pred, ids):
    return float(np.mean([consistent(pred[i]) for i in ids]))


# ---------------------------------------------------------------- loaders

def j_preds(path):
    """Free argmax and the projection of script 14."""
    z = np.load(path)
    te = list(z["te_ids"])
    p = {f: z["test_" + f] for f in FIELDS}
    free, proj = {}, {}
    for n, rid in enumerate(te):
        row = {f: J_LABELS[f][int(p[f][n].argmax())] for f in FIELDS}
        free[rid] = dict(row)

        def best_non_na(f):
            return next(J_LABELS[f][o] for o in np.argsort(-p[f][n])
                        if J_LABELS[f][o] != "N/A")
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
        proj[rid] = row
    return free, proj


def ckpt_probs(path):
    """predict_test.py --save-probs: {ckpt path: {field: (n, k)}}, in fold order."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    ids = [str(i) for i in d["ids"]]
    labels = {f: list(v) for f, v in d["labels"].items()}
    probs = [{f: d["probs"][c][f].float().numpy() for f in FIELDS}
             for c in sorted(d["probs"])]
    return ids, labels, probs


def argmax_preds(ids, labels, members):
    avg = {f: np.mean([m[f] for m in members], axis=0) for f in FIELDS}
    return {rid: {f: labels[f][int(avg[f][n].argmax())] for f in FIELDS}
            for n, rid in enumerate(ids)}


def oof(run_dir):
    """Out-of-fold labels from predictions_val.json: (gold, pred) keyed by id."""
    gold, pred = {}, {}
    for p in sorted(glob.glob(os.path.join(run_dir, "fold*", "predictions_val.json"))):
        for r in json.load(open(p, encoding="utf-8")):
            gold[r["id"]] = {f: na(r["ground_truth"][f]) for f in FIELDS}
            pred[r["id"]] = {f: na(r["prediction"][f]) for f in FIELDS}
    return gold, pred


def rev_dir(seed, name):
    return sorted(glob.glob(os.path.join(EXP, "rev_s%d" % seed, "*_" + name)))[-1]


# ---------------------------------------------------------------- formatting

def ms(xs, d=4):
    xs = np.asarray(xs, dtype=float)
    if len(xs) == 1:
        return "%.*f" % (d, xs[0])
    return "%.*f ± %.*f" % (d, xs.mean(), d, xs.std(ddof=1))


def row(name, cells):
    return "| %s | %s |" % (name, " | ".join(cells))


def main():
    gold = load_csv(GOLD)
    ids = sorted(gold)
    S = Scorer(gold, ids)
    R = {}  # everything that goes to json
    L = []
    A = L.append
    A("# Revision runs")
    A("")
    A("Generated by `research/scripts/56_revision_runs.py` from "
      "`experiments/rev_s{42,13,77}/` (RunPod, RTX 4090), the original runs in "
      "`../experiments/` (TITAN RTX) and `submissions/`, against the public gold "
      "labels. Overall = unweighted mean of the four task Macro-F1 scores. "
      "`a ± b` is the mean and sample standard deviation over initialisation "
      "seeds 42, 13 and 77; folds use split seed 42 everywhere. Intervals are 95%% "
      "paired bootstrap intervals over the 2,000 test instances (%d resamples, "
      "seed %d); for differences of seed means, each resample averages the "
      "per-seed differences, so the interval covers test-set sampling only, not "
      "the choice of seeds." % (BOOT, BOOT_SEED))
    A("")
    cols = ["overall", "PS", "ES", "EQ", "VT"]

    # ------------------------------------------------ 1 formulation
    sys_ = {}
    for s in SEEDS:
        free, proj = j_preds(os.path.join(EXP, "rev_s%d" % s, "J",
                                          "joint_multitask_probs_J_s%d.npz" % s))
        sys_[("J free", s)] = free
        sys_[("J proj", s)] = proj
        sys_[("D", s)] = load_csv(os.path.join(EXP, "rev_s%d" % s, "D",
                                               "dedicated_heads_D_s%d.csv" % s))
    free, proj = j_preds(os.path.join(EXP, "rev_s42", "Jw",
                                      "joint_multitask_probs_Jw_s42.npz"))
    sys_[("Jw free", 42)], sys_[("Jw proj", 42)] = free, proj
    enc = {k: S.enc(v) for k, v in sys_.items()}
    sc = {k: S.scores(v) for k, v in enc.items()}
    bt = {k: S.boot(v) for k, v in enc.items()}

    A("## 1. Formulation (Table 5)")
    A("")
    A("J: shared encoder, four heads, unweighted task losses (script 14). "
      "D: factorized cascade, one encoder per task trained on the applicable "
      "subset (script 13). Both: RoBERTa-wwm-ext-large, 5-fold CV on train+val, "
      "15 epochs, OneCycle lr 1e-5, last epoch, test probabilities averaged over "
      "the five fold models. Jw: J with task losses weighted 0.20/0.30/0.35/0.15, "
      "seed 42 only.")
    A("")
    A(row("system", cols + ["exact", "SCR"]))
    A("|---|" + "---:|" * (len(cols) + 2))
    R["formulation"] = {}
    for name in ["J free", "J proj", "D", "Jw free", "Jw proj"]:
        seeds = [s for s in SEEDS if (name, s) in sc]
        cells = [ms([sc[(name, s)][c] for s in seeds]) for c in cols]
        cells += [ms([sc[(name, s)]["exact"] for s in seeds]),
                  "%.1f%%" % (100 * np.mean([scr(sys_[(name, s)], ids) for s in seeds]))]
        A(row(name + ("" if len(seeds) > 1 else " (seed 42)"), cells))
        R["formulation"][name] = {s: sc[(name, s)] for s in seeds}
    A("")
    A("Per seed, overall:")
    A("")
    A(row("seed", ["J free", "J proj", "D", "D − J proj", "95% CI"]))
    A("|---|---:|---:|---:|---:|---:|")
    for s in SEEDS:
        d = bt[("D", s)] - bt[("J proj", s)]
        A(row(str(s), ["%.4f" % sc[("J free", s)]["overall"],
                       "%.4f" % sc[("J proj", s)]["overall"],
                       "%.4f" % sc[("D", s)]["overall"],
                       "%+.4f" % (sc[("D", s)]["overall"] - sc[("J proj", s)]["overall"]),
                       "[%+.4f, %+.4f]" % ci(d)]))
    A("")

    def mean_delta(a, b, seeds=SEEDS):
        point = np.mean([sc[(a, s)]["overall"] - sc[(b, s)]["overall"] for s in seeds])
        dist = np.mean([bt[(a, s)] - bt[(b, s)] for s in seeds], axis=0)
        return point, ci(dist)

    def task_delta(a, b, c, seeds=SEEDS):
        return np.mean([sc[(a, s)][c] - sc[(b, s)][c] for s in seeds])

    A("Differences of seed means (overall), and per task:")
    A("")
    A(row("comparison", ["Δ overall", "95% CI", "ΔPS", "ΔES", "ΔEQ", "ΔVT"]))
    A("|---|---:|---:|---:|---:|---:|---:|")
    R["formulation_deltas"] = {}
    for a, b, seeds in [("D", "J proj", SEEDS), ("D", "J free", SEEDS),
                        ("J proj", "J free", SEEDS), ("Jw proj", "J proj", [42]),
                        ("Jw free", "J free", [42])]:
        p, (lo, hi) = mean_delta(a, b, seeds)
        td = {c: float(task_delta(a, b, c, seeds)) for c in cols[1:]}
        lab = "%s − %s%s" % (a, b, "" if len(seeds) > 1 else " (seed 42)")
        A(row(lab, ["%+.4f" % p, "[%+.4f, %+.4f]" % (lo, hi)]
              + ["%+.4f" % td[c] for c in cols[1:]]))
        R["formulation_deltas"][lab] = {"delta": float(p), "ci": [lo, hi], **td}
    A("")

    # ------------------------------------------------ 2 submitted recipe
    cp = {}
    for s in SEEDS:
        for name in ["C", "A1", "A3"]:
            cp[(name, s)] = ckpt_probs(os.path.join(EXP, "rev_s%d" % s,
                                                    "%s_test_probs.pt" % name))
    te_ids, labels, _ = cp[("C", 42)]
    assert sorted(te_ids) == ids

    def ens(members):
        e = S.enc(argmax_preds(te_ids, labels, members))
        return e, S.scores(e), S.boot(e)

    C = {s: ens(cp[("C", s)][2]) for s in SEEDS}
    orig_rob = S.enc(load_csv(os.path.join(SUBS, "roberta_large_cv5_ensemble.csv")))
    orig_rob_sc, orig_rob_bt = S.scores(orig_rob), S.boot(orig_rob)

    cv = {}
    for s in SEEDS:
        g, p = oof(rev_dir(s, "C"))
        cv[s] = S_oof_scores(g, p)
    g0, p0 = oof(os.path.join(ORIG, ORIG_RUNS["RoBERTa"]))
    cv_orig = S_oof_scores(g0, p0)

    A("## 2. Submitted recipe (RoBERTa, C) over three seeds")
    A("")
    A("C: `scripts/train_baseline.py`, the submitted RoBERTa recipe (lr 4e-5, "
      "balanced class weights, fp16, linear warmup 0.1, best epoch by the "
      "selection criterion), 5-fold CV on train+val; test = probability average "
      "of the five fold models, raw argmax. OOF = the five validation folds "
      "pooled (2,000 rows).")
    A("")
    A(row("run", ["OOF overall", "test overall", "PS", "ES", "EQ", "VT"]))
    A("|---|---:|---:|---:|---:|---:|---:|")
    A(row("original seed 42 (TITAN RTX, submitted)",
          ["%.4f" % cv_orig["overall"], "%.4f" % orig_rob_sc["overall"]]
          + ["%.4f" % orig_rob_sc[c] for c in cols[1:]]))
    for s in SEEDS:
        A(row("rerun seed %d (RTX 4090)" % s,
              ["%.4f" % cv[s]["overall"], "%.4f" % C[s][1]["overall"]]
              + ["%.4f" % C[s][1][c] for c in cols[1:]]))
    A(row("rerun mean ± sd", [ms([cv[s]["overall"] for s in SEEDS]),
                              ms([C[s][1]["overall"] for s in SEEDS])]
          + [ms([C[s][1][c] for s in SEEDS]) for c in cols[1:]]))
    d = C[42][2] - orig_rob_bt
    A("")
    A("Rerun seed 42 − original seed 42 (same folds, seed and recipe; GPU, "
      "library versions and nondeterminism differ): %+.4f [%+.4f, %+.4f]."
      % ((C[42][1]["overall"] - orig_rob_sc["overall"],) + ci(d)))
    A("")
    R["C"] = {"orig_seed42": {"oof": cv_orig, "test": orig_rob_sc},
              **{"seed%d" % s: {"oof": cv[s], "test": C[s][1]} for s in SEEDS},
              "rerun_minus_orig_seed42": {
                  "delta": C[42][1]["overall"] - orig_rob_sc["overall"], "ci": ci(d)}}

    # ------------------------------------------------ 3 ensembles, same member count
    C3 = ens([m for s in SEEDS for m in cp[("C", s)][2]])
    three = S.enc(load_csv(os.path.join(SUBS, "ens_3way_raw.csv")))
    three_sc, three_bt = S.scores(three), S.boot(three)
    c1_mean = np.mean([C[s][1]["overall"] for s in SEEDS])
    c1_bt = np.mean([C[s][2] for s in SEEDS], axis=0)

    A("## 3. Ensembles with the same number of members (R4)")
    A("")
    A(row("ensemble", ["members", "overall", "micro", "exact", "PS", "ES", "EQ", "VT"]))
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    A(row("RoBERTa, 1 seed (mean of 3 seeds)",
          ["5", ms([C[s][1]["overall"] for s in SEEDS]),
           ms([C[s][1]["micro"] for s in SEEDS]), ms([C[s][1]["exact"] for s in SEEDS])]
          + [ms([C[s][1][c] for s in SEEDS]) for c in cols[1:]]))
    A(row("RoBERTa, 3 seeds (rerun)", ["15"] + ["%.4f" % C3[1][c] for c in
                                                ["overall", "micro", "exact"] + cols[1:]]))
    A(row("RoBERTa + MacBERT + DeBERTa, 1 seed (submitted)",
          ["15"] + ["%.4f" % three_sc[c] for c in ["overall", "micro", "exact"] + cols[1:]]))
    A("")
    comps = [("RoBERTa 3 seeds − RoBERTa 1 seed (mean)", C3[1]["overall"] - c1_mean,
              C3[2] - c1_bt),
             ("three backbones − RoBERTa 3 seeds", three_sc["overall"] - C3[1]["overall"],
              three_bt - C3[2]),
             ("three backbones − RoBERTa 1 seed (mean of reruns)",
              three_sc["overall"] - c1_mean, three_bt - c1_bt)]
    A(row("comparison", ["Δ overall", "95% CI"]))
    A("|---|---:|---:|")
    R["ensembles"] = {"C_1seed_mean": c1_mean, "C_3seed": C3[1], "three_backbone": three_sc,
                      "deltas": {}}
    for name, p, dist in comps:
        A(row(name, ["%+.4f" % p, "[%+.4f, %+.4f]" % ci(dist)]))
        R["ensembles"]["deltas"][name] = {"delta": float(p), "ci": ci(dist)}
    A("")
    A("The three-backbone ensemble was trained on the TITAN RTX; the RoBERTa "
      "reruns on RTX 4090. Its RoBERTa members are the original seed-42 run.")
    A("")

    # ------------------------------------------------ 4 ablation
    A("## 4. Ablation: training data and fold averaging (RoBERTa)")
    A("")
    A("A1: official train (1,000 rows) only, epoch chosen on official val. "
      "One fold of C: 80%% of train+val (1,600 rows), epoch chosen on its "
      "validation fold; mean over the five folds. A3: all 2,000 rows, a fixed "
      "number of epochs (median best epoch of C for that seed: %s), no "
      "validation. C: average of the five fold models. All single models except "
      "C." % ", ".join("%d→%s" % (s, open(os.path.join(EXP, "rev_s%d" % s,
                                                         "A3_epochs.txt")).read().strip())
                       for s in SEEDS))
    A("")
    ab = {}
    for s in SEEDS:
        ab[("A1", s)] = ens(cp[("A1", s)][2])
        ab[("A3", s)] = ens(cp[("A3", s)][2])
        ab[("C", s)] = C[s]
        folds = [ens([m]) for m in cp[("C", s)][2]]
        ab[("fold", s)] = (None, {c: float(np.mean([f[1][c] for f in folds]))
                                  for c in folds[0][1]},
                           np.mean([f[2] for f in folds], axis=0))
    names = [("A1", "A1: train 1,000, single model"),
             ("fold", "one fold of C: 1,600, single model"),
             ("A3", "A3: train+val 2,000, single model"),
             ("C", "C: five-fold average")]
    A(row("setting", ["overall"] + cols[1:]))
    A("|---|---:|---:|---:|---:|---:|")
    R["ablation"] = {}
    for k, lab in names:
        A(row(lab, [ms([ab[(k, s)][1][c] for s in SEEDS]) for c in cols]))
        R["ablation"][k] = {s: ab[(k, s)][1] for s in SEEDS}
    A("")
    A(row("step", ["Δ overall (seed mean)", "95% CI"]))
    A("|---|---:|---:|")
    R["ablation_deltas"] = {}
    for a, b, lab in [("fold", "A1", "more data: one fold − A1"),
                      ("A3", "fold", "all data, no validation: A3 − one fold"),
                      ("C", "fold", "fold averaging: C − one fold"),
                      ("C", "A3", "C − A3")]:
        p = np.mean([ab[(a, s)][1]["overall"] - ab[(b, s)][1]["overall"] for s in SEEDS])
        dist = np.mean([ab[(a, s)][2] - ab[(b, s)][2] for s in SEEDS], axis=0)
        A(row(lab, ["%+.4f" % p, "[%+.4f, %+.4f]" % ci(dist)]))
        R["ablation_deltas"][lab] = {"delta": float(p), "ci": ci(dist)}
    A("")

    # ------------------------------------------------ 5 complementarity
    groups = {"three backbones (original, seed 42)":
              {k: oof(os.path.join(ORIG, v)) for k, v in ORIG_RUNS.items()},
              "RoBERTa, three seeds (rerun)":
              {"s%d" % s: oof(rev_dir(s, "C")) for s in SEEDS}}
    A("## 5. Complementarity on out-of-fold labels (R7)")
    A("")
    A("Pooled OOF labels of the 2,000 train+val rows (only labels were saved, "
      "so the vote is a majority vote over three members; when all three "
      "differ, the first member's label is used). phi: correlation of the "
      "per-row error indicators of two members. disagree: share of rows where "
      "two members' labels differ. any-correct: share of rows where at least "
      "one member is correct (an upper bound for any combination rule). All pair "
      "statistics are means over the three pairs.")
    A("")
    A(row("group", ["task", "single Macro-F1", "vote Macro-F1", "phi",
                    "disagree", "accuracy (best) → any-correct"]))
    A("|---|---|---:|---:|---:|---:|---:|")
    R["complementarity"] = {}
    for gname, runs in groups.items():
        keys = list(runs)
        g = runs[keys[0]][0]
        oid = sorted(g)
        assert all(sorted(runs[k][1]) == oid for k in keys)
        R["complementarity"][gname] = {}
        for f in FIELDS:
            gv = np.array([g[i][f] for i in oid])
            pv = {k: np.array([runs[k][1][i][f] for i in oid]) for k in keys}
            err = {k: (pv[k] != gv).astype(float) for k in keys}
            single = [macro_str(gv, pv[k], f) for k in keys]
            a, b, c = (pv[k] for k in keys)
            vote = np.where(b == c, b, a)
            phi = np.mean([np.corrcoef(err[x], err[y])[0, 1]
                           for x, y in combinations(keys, 2)])
            dis = np.mean([np.mean(pv[x] != pv[y]) for x, y in combinations(keys, 2)])
            best_acc = max(1 - err[k].mean() for k in keys)
            anyc = 1 - np.mean(np.prod([err[k] for k in keys], axis=0))
            A(row(gname if f == FIELDS[0] else "",
                  [SHORT[f], " / ".join("%.3f" % x for x in single),
                   "%.3f" % macro_str(gv, vote, f), "%.2f" % phi, "%.1f%%" % (100 * dis),
                   "%.3f → %.3f" % (best_acc, anyc)]))
            R["complementarity"][gname][SHORT[f]] = {
                "single": single, "vote": macro_str(gv, vote, f), "phi": float(phi),
                "disagree": float(dis), "best_acc": float(best_acc), "any": float(anyc)}
        ov_single = [np.mean([macro_str(np.array([g[i][f] for i in oid]),
                                        np.array([runs[k][1][i][f] for i in oid]), f)
                              for f in FIELDS]) for k in keys]
        ov_vote = np.mean([R["complementarity"][gname][SHORT[f]]["vote"] for f in FIELDS])
        A(row("", ["overall", " / ".join("%.3f" % x for x in ov_single),
                   "%.3f" % ov_vote, "", "", ""]))
        R["complementarity"][gname]["overall"] = {"single": ov_single, "vote": ov_vote}
    rb = oof(os.path.join(ORIG, ORIG_RUNS["RoBERTa"]))[1]
    rr = oof(rev_dir(42, "C"))[1]
    oid = sorted(rb)
    rr_dis = {SHORT[f]: float(np.mean([rb[i][f] != rr[i][f] for i in oid])) for f in FIELDS}
    A("")
    A("Original RoBERTa seed 42 against its rerun (same seed, folds and recipe, "
      "different GPU): disagreement " + ", ".join("%s %.1f%%" % (k, 100 * v)
                                                  for k, v in rr_dis.items()) + ".")
    R["complementarity"]["rerun_vs_orig_disagree"] = rr_dis

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "revision_runs.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "revision_runs.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=lambda o: o.tolist()
                  if hasattr(o, "tolist") else str(o))
    print("\n".join(L))


def macro_str(g, p, f):
    """Macro-F1 of two string label arrays over all classes of task f."""
    assert set(g) | set(p) <= set(J_LABELS[f]), f
    f1 = []
    for c in J_LABELS[f]:
        tp = np.sum((g == c) & (p == c))
        d = np.sum(g == c) + np.sum(p == c)
        f1.append(2 * tp / d if d else 0.0)
    return float(np.mean(f1))


def S_oof_scores(gold, pred):
    oid = sorted(gold)
    per = {SHORT[f]: macro_str(np.array([gold[i][f] for i in oid]),
                               np.array([pred[i][f] for i in oid]), f) for f in FIELDS}
    return {"overall": float(np.mean(list(per.values()))), **per}


if __name__ == "__main__":
    main()
