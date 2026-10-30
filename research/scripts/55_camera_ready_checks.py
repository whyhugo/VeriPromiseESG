"""Camera-ready checks for the submitted paper (paper 80).

Recomputes, from the submission files and the public gold labels, every
test-set number the reviewers questioned, so the revised paper can cite one
script for them:

  Table 3   overall and per-task Macro-F1, Micro-F1, weighted F1
  Table 6   evidence_quality confusion matrix of the submitted (raw) system
  Sec 6.4   oracle gate, run on BOTH the submitted raw system and the tuned
            one (the submitted text used the tuned one), with two fill rules
            for rows whose gold evidence is Yes but whose prediction is N/A
  Table 7   paired bootstrap of overall Macro-F1 differences (no script for
            the submitted table survived)

"Overall Macro-F1" is the unweighted mean of the four task Macro-F1 scores,
each over the task's full label set (N/A included; a class absent from both
gold and predictions scores 0), as in the paper and the training code. The competition-weighted score is reported next to it only so the
two can be told apart. Pure Python: runs without numpy or sklearn.
"""
import argparse
import csv
import os
import random
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GOLD = os.path.join(ROOT, "data", "veripromiseesgdataset", "vpesg4k_test_2000.csv")
SUBS = os.path.join(ROOT, "submissions")
OUT = os.path.join(ROOT, "research", "output")

FIELDS = ["promise_status", "evidence_status", "evidence_quality",
          "verification_timeline"]
SHORT = {"promise_status": "PS", "evidence_status": "ES",
         "evidence_quality": "EQ", "verification_timeline": "VT"}
COMP_W = {"promise_status": 0.20, "evidence_status": 0.30,
          "evidence_quality": 0.35, "verification_timeline": 0.15}
SYSTEMS = {"rob": "roberta_large_cv5_ensemble.csv",
           "raw": "ens_3way_raw.csv",
           "tuned": "ens_3way_tuned.csv",
           "rob_tuned": "roberta_large_cv5_ensemble_tuned.csv"}
ES, EQ = "evidence_status", "evidence_quality"
LABELS = {"promise_status": ["No", "Yes"],
          "evidence_status": ["N/A", "No", "Yes"],
          "evidence_quality": ["Clear", "Misleading", "N/A", "Not Clear"],
          "verification_timeline": ["N/A", "already", "between_2_and_5_years",
                                    "more_than_5_years", "within_2_years"]}


def na(v):
    v = (v or "").strip()
    return "N/A" if v in ("", "N/A") else v


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        return {r["id"]: {k: na(r.get(k)) for k in FIELDS} for r in csv.DictReader(f)}


def f1_from_conf(conf, labels):
    """conf: Counter[(gold, pred)] -> (macro, micro, weighted)."""
    n = sum(conf.values())
    tp = {c: conf[(c, c)] for c in labels}
    gold_n = Counter()
    pred_n = Counter()
    for (g, p), v in conf.items():
        gold_n[g] += v
        pred_n[p] += v
    f1 = {}
    for c in labels:
        d = gold_n[c] + pred_n[c]
        f1[c] = 2 * tp[c] / d if d else 0.0
    macro = sum(f1.values()) / len(labels)
    micro = sum(tp.values()) / n
    weighted = sum(f1[c] * gold_n[c] for c in labels) / n
    return macro, micro, weighted, f1


def task_scores(gold, pred, ids, field, labels=None):
    conf = Counter((gold[i][field], pred[i][field]) for i in ids)
    labels = labels or LABELS[field]
    assert {g for g, _ in conf} | {p for _, p in conf} <= set(labels), field
    return f1_from_conf(conf, labels)


def overall(gold, pred, ids):
    per = {f: task_scores(gold, pred, ids, f) for f in FIELDS}
    mean = lambda k: sum(per[f][k] for f in FIELDS) / 4
    return {"macro": mean(0), "micro": mean(1), "weighted": mean(2),
            "comp": sum(COMP_W[f] * per[f][0] for f in FIELDS),
            "exact": sum(all(gold[i][f] == pred[i][f] for f in FIELDS)
                         for i in ids) / len(ids),
            "per": {f: per[f][0] for f in FIELDS}}


def oracle_gate(gold, pred, ids, fill):
    """EQ with gold evidence_status as the gate.

    fill="Clear": rows gold-gated in but predicted N/A get Clear (the rule
    script 17 used for the submitted paper; Clear is also the majority
    substantive class). fill="drop": leave them N/A, i.e. the oracle only
    removes false-positive gate calls.
    """
    out = {}
    for i in ids:
        p = pred[i][EQ]
        if gold[i][ES] != "Yes":
            q = "N/A"
        elif p != "N/A":
            q = p
        else:
            q = "N/A" if fill == "drop" else "Clear"
        out[i] = {**pred[i], EQ: q}
    return out


def boot_delta(gold, a, b, ids, n, seed):
    """Paired bootstrap of overall Macro-F1(a) - Macro-F1(b)."""
    rng = random.Random(seed)
    ka = {f: [(gold[i][f], a[i][f]) for i in ids] for f in FIELDS}
    kb = {f: [(gold[i][f], b[i][f]) for i in ids] for f in FIELDS}
    m = len(ids)
    deltas = []
    for _ in range(n):
        w = Counter(rng.randrange(m) for _ in range(m))
        d = 0.0
        for f in FIELDS:
            for src, sign in ((ka, 1), (kb, -1)):
                conf = Counter()
                for j, c in w.items():
                    conf[src[f][j]] += c
                d += sign * f1_from_conf(conf, LABELS[f])[0] / 4
        deltas.append(d)
    deltas.sort()
    return deltas[int(0.025 * n)], deltas[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261030)
    args = ap.parse_args()

    gold = load(GOLD)
    ids = sorted(gold)
    sub = {k: load(os.path.join(SUBS, v)) for k, v in SYSTEMS.items()}
    res = {k: overall(gold, s, ids) for k, s in sub.items()}

    L = []
    A = L.append
    A("# Camera-ready checks")
    A("")
    A("Generated by `research/scripts/55_camera_ready_checks.py` from "
      "`submissions/` and the public gold labels "
      "(`data/veripromiseesgdataset/vpesg4k_test_2000.csv`). Overall = "
      "unweighted mean of the four task scores; `comp.` is the competition "
      "weighting (0.20/0.30/0.35/0.15), shown only to keep the two apart.")
    A("")
    A("## Table 3")
    A("")
    A("| system | Macro-F1 | Micro-F1 | Weighted F1 | PS | ES | EQ | VT | comp. | exact match |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in SYSTEMS:
        r = res[k]
        A("| %s | %.4f | %.4f | %.4f | %s | %.4f | %.4f |"
          % (SYSTEMS[k], r["macro"], r["micro"], r["weighted"],
             " | ".join("%.4f" % r["per"][f] for f in FIELDS),
             r["comp"], r["exact"]))
    A("")

    A("## Table 6: `evidence_quality` confusion, submitted (raw) system")
    A("")
    cats = ["Clear", "Not Clear", "Misleading", "N/A"]
    M = Counter((gold[i][EQ], sub["raw"][i][EQ]) for i in ids)
    A("| gold \\ pred | %s | recall |" % " | ".join(cats))
    A("|---|%s---:|" % ("---:|" * len(cats)))
    for g in cats:
        row = [M[(g, p)] for p in cats]
        A("| %s (n=%d) | %s | %.3f |" % (g, sum(row), " | ".join(map(str, row)),
                                         M[(g, g)] / max(1, sum(row))))
    A("")

    A("## Section 6.4: oracle gate")
    A("")
    A("Gold `evidence_status` replaces the predicted gate; the EQ predictions "
      "are otherwise unchanged. Rows gated in by gold but predicted `N/A` "
      "have no quality prediction, so a fill rule is needed: `Clear` "
      "(the rule the submitted analysis used, undocumented in the paper) or "
      "leave `N/A` (the oracle only removes false-positive gate calls).")
    A("")
    A("| system | EQ Macro-F1 | oracle, fill Clear | gain | oracle, leave N/A | gain | rows filled |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for k in ("raw", "tuned"):
        p = sub[k]
        base = task_scores(gold, p, ids, EQ)[0]
        oc = task_scores(gold, oracle_gate(gold, p, ids, "Clear"), ids, EQ)[0]
        od = task_scores(gold, oracle_gate(gold, p, ids, "drop"), ids, EQ)[0]
        filled = sum(gold[i][ES] == "Yes" and p[i][EQ] == "N/A" for i in ids)
        A("| %s | %.4f | %.4f | %+.4f | %.4f | %+.4f | %d |"
          % (SYSTEMS[k], base, oc, oc - base, od, od - base, filled))
    A("")
    for k in ("raw", "tuned"):
        p = sub[k]
        fp_na = sum(gold[i][ES] == "N/A" and p[i][ES] == "Yes" for i in ids)
        fp_no = sum(gold[i][ES] == "No" and p[i][ES] == "Yes" for i in ids)
        no_n = sum(gold[i][ES] == "No" for i in ids)
        no_rec = sum(gold[i][ES] == "No" and p[i][ES] == "No" for i in ids) / no_n
        A("- %s: predicts evidence for %d rows with gold ES not Yes "
          "(%d no promise, %d promise without evidence); recall on ES=No %.3f."
          % (SYSTEMS[k], fp_na + fp_no, fp_na, fp_no, no_rec))
    A("")

    A("## Error propagation along the label hierarchy (submitted raw system)")
    A("")
    A("Each downstream task is substantive only when its parent is Yes "
      "(ES and VT under PS, EQ under ES). Its errors split into gate errors "
      "(the task predicts N/A where gold is substantive, or the reverse) and "
      "content errors (both substantive, wrong class). The oracle applies the "
      "gold parent: rows whose gold parent is not Yes become N/A; rows the "
      "gold parent lets in but the task predicted N/A stay N/A, or get the "
      "task's majority substantive class. PS -> EQ has no fill column: "
      "a promise alone does not make EQ substantive.")
    A("")
    A("| edge | errors | gate: false N/A | gate: false substantive | content | "
      "Macro-F1 | oracle, leave N/A | gain | oracle, fill majority | gain |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    p = sub["raw"]
    edges = [("PS -> ES", "promise_status", ES, "Yes"),
             ("PS -> VT", "promise_status", "verification_timeline", "already"),
             ("PS -> EQ", "promise_status", EQ, None),
             ("ES -> EQ", ES, EQ, "Clear")]
    for name, parent, child, major in edges:
        err = [i for i in ids if gold[i][child] != p[i][child]]
        f_na = sum(p[i][child] == "N/A" for i in err)
        f_sub = sum(gold[i][child] == "N/A" for i in err)
        base = task_scores(gold, p, ids, child)[0]
        row = [name, len(err), f_na, f_sub, len(err) - f_na - f_sub, base]
        for fill in ("N/A", major):
            if fill is None:  # gold PS=Yes does not make EQ substantive
                row += [float("nan")] * 2
                continue
            o = {}
            for i in ids:
                q = p[i][child]
                if gold[i][parent] != "Yes":
                    q = "N/A"
                elif q == "N/A":
                    q = fill
                o[i] = {child: q}
            s = task_scores(gold, o, ids, child)[0]
            row += [s, s - base]
        A("| %s | %d | %d | %d | %d | %.4f | %.4f | %+.4f | %.4f | %+.4f |"
          % tuple(row))
    A("")

    A("## Table 7: paired bootstrap of overall Macro-F1 differences")
    A("")
    A("%d resamples of the 2,000 test rows, seed %d, percentile 95%% interval."
      % (args.boot, args.seed))
    A("")
    A("| comparison | delta | 95% CI |")
    A("|---|---:|---|")
    for name, a, b in [("threshold tuning, three-backbone", "tuned", "raw"),
                       ("threshold tuning, RoBERTa only", "rob_tuned", "rob"),
                       ("three backbones over RoBERTa only (raw)", "raw", "rob")]:
        lo, hi = boot_delta(gold, sub[a], sub[b], ids, args.boot, args.seed)
        A("| %s | %+.4f | [%+.4f, %+.4f] |"
          % (name, res[a]["macro"] - res[b]["macro"], lo, hi))
    A("")

    os.makedirs(OUT, exist_ok=True)
    dest = os.path.join(OUT, "camera_ready_checks.md")
    with open(dest, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote", dest)


if __name__ == "__main__":
    main()
