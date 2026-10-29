"""The control that makes scripts 12 and 13 interpretable.

Script 13 compared a dedicated-head cascade (single encoder) against the
competition submission (3 backbones x 5 folds) and found -0.0324. That number
confounds three things at once:

  1. dedicated heads vs one shared encoder with four heads
  2. a single model vs a three-backbone ensemble
  3. hierarchy enforced by construction vs free prediction

This script removes confounds 2 and 3 by training the joint four-head
multi-task model on the *same* encoder, the *same* folds and the *same* seed as
script 13, with each head predicting its full label set including N/A. Comparing
it against script 13 isolates confound 1, and comparing its free predictions
against its own repaired predictions isolates confound 3.

Three systems, all from the same 5-fold run:

  joint-free      four heads, independent argmax, hierarchy not enforced
  joint-repaired  same probabilities, projected onto the feasible set
  (script 13)     dedicated cascade, hierarchy true by construction

5-fold CV on train+val, test touched once.
"""
import argparse
import csv
import io
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "veripromiseesgdataset")
SUBS = os.path.join(ROOT, "submissions")
OUT = os.path.join(ROOT, "research", "output")
CACHE = os.path.join(ROOT, "research", "artifacts")
os.makedirs(OUT, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)
SEED = 20260824

FIELDS = [("promise_status", 0.20), ("evidence_status", 0.30),
          ("evidence_quality", 0.35), ("verification_timeline", 0.15)]
LABELS = {
    "promise_status": ["No", "Yes"],
    "evidence_status": ["N/A", "No", "Yes"],
    "evidence_quality": ["N/A", "Not Clear", "Clear", "Misleading"],
    "verification_timeline": ["N/A", "already", "within_2_years",
                              "between_2_and_5_years", "more_than_5_years"],
}


def load(fn):
    return list(csv.DictReader(open(os.path.join(D, fn), encoding="utf-8-sig")))


def na(v):
    v = (v or "").strip()
    return "N/A" if v in ("", "N/A") else v


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class MultiDS(Dataset):
    def __init__(self, rows, tok, maxlen, with_y=True):
        self.rows, self.tok, self.m, self.with_y = rows, tok, maxlen, with_y

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        e = self.tok(r["data"] or "", truncation=True, max_length=self.m,
                     padding="max_length", return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in e.items()}
        ys = []
        for f, _ in FIELDS:
            ys.append(LABELS[f].index(na(r[f])) if self.with_y and na(r[f]) in LABELS[f] else 0)
        return item, torch.tensor(ys)


class JointModel(nn.Module):
    def __init__(self, name):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        self.enc = AutoModel.from_pretrained(name)
        h = AutoConfig.from_pretrained(name).hidden_size
        self.drop = nn.Dropout(0.1)
        self.heads = nn.ModuleList(
            [nn.Linear(h, len(LABELS[f])) for f, _ in FIELDS])

    def forward(self, **enc):
        out = self.enc(**enc).last_hidden_state[:, 0]
        out = self.drop(out)
        return [h(out) for h in self.heads]


def run_fold(tr_rows, eval_rows_list, model_name, maxlen, epochs, bs, lr, task_w):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = JointModel(model_name).to("cuda")
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=0.01)
    dl = DataLoader(MultiDS(tr_rows, tok, maxlen), batch_size=bs, shuffle=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(1, len(dl) * epochs), pct_start=0.1)

    weights = []
    for j, (f, _) in enumerate(FIELDS):
        y = np.array([LABELS[f].index(na(r[f])) for r in tr_rows
                      if na(r[f]) in LABELS[f]])
        cnt = np.bincount(y, minlength=len(LABELS[f])).astype(float)
        weights.append(torch.tensor(len(y) / (len(LABELS[f]) * np.maximum(cnt, 1)),
                                    dtype=torch.float32, device="cuda"))
    losses = [nn.CrossEntropyLoss(weight=w) for w in weights]
    scaler = torch.amp.GradScaler("cuda")

    mdl.train()
    for _ in range(epochs):
        for enc, ys in dl:
            enc = {k: v.to("cuda") for k, v in enc.items()}
            ys = ys.to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs = mdl(**enc)
                loss = sum(task_w[j] * losses[j](outs[j].float(), ys[:, j])
                           for j in range(len(FIELDS)))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

    mdl.eval()
    results = []
    for rows in eval_rows_list:
        dle = DataLoader(MultiDS(rows, tok, maxlen, with_y=False), batch_size=bs * 2)
        acc = [[] for _ in FIELDS]
        with torch.no_grad():
            for enc, _ in dle:
                enc = {k: v.to("cuda") for k, v in enc.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs = mdl(**enc)
                for j, o in enumerate(outs):
                    acc[j].append(torch.softmax(o.float(), -1).cpu().numpy())
        results.append([np.concatenate(a) for a in acc])
    del mdl
    torch.cuda.empty_cache()
    return results


def official(gold_rows, pm):
    tot, comp = 0.0, {}
    for f, w in FIELDS:
        y = [na(r[f]) for r in gold_rows]
        p = [na(pm[r["id"]][f]) for r in gold_rows]
        m = f1_score(y, p, average="macro", zero_division=0)
        comp[f] = m
        tot += w * m
    return tot, comp


def scr(pm, rows):
    bad = 0
    for r in rows:
        p = pm[r["id"]]
        ps, tl = na(p["promise_status"]), na(p["verification_timeline"])
        es, eq = na(p["evidence_status"]), na(p["evidence_quality"])
        v = False
        if ps == "No":
            v = tl != "N/A" or es != "N/A" or eq != "N/A"
        else:
            v = tl == "N/A" or es == "N/A"
        if es == "No" and eq != "N/A":
            v = True
        if es == "Yes" and eq == "N/A":
            v = True
        bad += bool(v)
    return 100.0 * (len(rows) - bad) / len(rows), bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hfl/chinese-roberta-wwm-ext-large")
    ap.add_argument("--maxlen", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=SEED,
                    help="initialisation seed; fold k uses seed + k")
    ap.add_argument("--split-seed", type=int, default=SEED,
                    help="fold split seed, kept fixed while --seed varies")
    ap.add_argument("--loss-weights", choices=["competition", "none"],
                    default="competition",
                    help="competition: task losses weighted .20/.30/.35/.15; "
                         "none: unweighted sum")
    ap.add_argument("--tag", default="",
                    help="suffix for output files, so runs do not overwrite each other")
    ap.add_argument("--out-dir", default=CACHE,
                    help="where per-fold and final probabilities are written")
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test: keep only the first N train+val and test rows")
    args = ap.parse_args()
    task_w = ([w for _, w in FIELDS] if args.loss_weights == "competition"
              else [1.0] * len(FIELDS))
    sfx = "_" + args.tag if args.tag else ""
    os.makedirs(args.out_dir, exist_ok=True)

    trv = load("vpesg4k_train_1000") + load("vpesg4k_val_1000")
    te = load("vpesg4k_test_2000.csv")
    if args.limit:
        trv, te = trv[:args.limit], te[:args.limit]
    strat = np.array([LABELS["evidence_quality"].index(na(r["evidence_quality"]))
                      if na(r["evidence_quality"]) in LABELS["evidence_quality"] else 0
                      for r in trv])

    test_prob = [np.zeros((len(te), len(LABELS[f]))) for f, _ in FIELDS]
    oof_prob = [np.zeros((len(trv), len(LABELS[f]))) for f, _ in FIELDS]
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.split_seed)
    for k, (ia, ib) in enumerate(skf.split(np.zeros(len(trv)), strat)):
        # One file per fold, so a pod that dies mid-run resumes where it stopped.
        fold_path = os.path.join(args.out_dir, "joint%s_fold%d.npz" % (sfx, k))
        if os.path.exists(fold_path):
            z = np.load(fold_path)
            res = [[z["oof_%d" % j] for j in range(len(FIELDS))],
                   [z["test_%d" % j] for j in range(len(FIELDS))]]
            print("fold %d/%d loaded from %s" % (k + 1, args.folds, fold_path), flush=True)
        else:
            set_seed(args.seed + k)
            res = run_fold([trv[i] for i in ia], [[trv[i] for i in ib], te],
                           args.model, args.maxlen, args.epochs, args.bs, args.lr,
                           task_w)
            np.savez(fold_path, val_idx=ib,
                     **{"oof_%d" % j: res[0][j] for j in range(len(FIELDS))},
                     **{"test_%d" % j: res[1][j] for j in range(len(FIELDS))})
            print("fold %d/%d done" % (k + 1, args.folds), flush=True)
        for j in range(len(FIELDS)):
            oof_prob[j][ib] = res[0][j]
            test_prob[j] += res[1][j] / args.folds

    np.savez(os.path.join(args.out_dir, "joint_multitask_probs%s.npz" % sfx),
             te_ids=np.array([r["id"] for r in te]),
             trv_ids=np.array([r["id"] for r in trv]),
             **{"test_" + f: test_prob[j] for j, (f, _) in enumerate(FIELDS)},
             **{"oof_" + f: oof_prob[j] for j, (f, _) in enumerate(FIELDS)})

    free = {}
    for i, r in enumerate(te):
        free[r["id"]] = {f: LABELS[f][int(test_prob[j][i].argmax())]
                         for j, (f, _) in enumerate(FIELDS)}

    rep = {}
    for i, r in enumerate(te):
        row = dict(free[r["id"]])
        if row["promise_status"] == "No":
            row.update({"verification_timeline": "N/A", "evidence_status": "N/A",
                        "evidence_quality": "N/A"})
        else:
            if row["verification_timeline"] == "N/A":
                j = [x for x, _ in FIELDS].index("verification_timeline")
                order = np.argsort(-test_prob[j][i])
                row["verification_timeline"] = next(
                    LABELS["verification_timeline"][o] for o in order
                    if LABELS["verification_timeline"][o] != "N/A")
            if row["evidence_status"] == "N/A":
                row["evidence_status"] = "Yes"
        if row["evidence_status"] != "Yes":
            row["evidence_quality"] = "N/A"
        elif row["evidence_quality"] == "N/A":
            j = [x for x, _ in FIELDS].index("evidence_quality")
            order = np.argsort(-test_prob[j][i])
            row["evidence_quality"] = next(
                LABELS["evidence_quality"][o] for o in order
                if LABELS["evidence_quality"][o] != "N/A")
        rep[r["id"]] = row

    L = []
    A = L.append
    A("# Joint multi-task control")
    A("")
    A("Generated by `research/scripts/14_joint_multitask_control.py`. Encoder "
      "`%s`, %d folds, %d epochs, lr %g, split seed %d, initialisation seed %d "
      "(fold k uses seed + k), task losses %s."
      % (args.model, args.folds, args.epochs, args.lr, args.split_seed, args.seed,
         "weighted .20/.30/.35/.15" if args.loss_weights == "competition"
         else "unweighted"))
    A("")
    A("`overall` is the unweighted mean of the four task Macro-F1 scores (the "
      "paper's metric); `comp.` is the competition weighting.")
    A("")
    A("| system | overall | comp. | PS | ES | EQ | VT | SCR |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag, pm in [("shared encoder, free argmax", free),
                    ("shared encoder, projected onto feasible set", rep)]:
        t, c = official(te, pm)
        s, _ = scr(pm, te)
        A("| %s | **%.4f** | %.4f | %.4f | %.4f | %.4f | %.4f | %.1f%% |"
          % (tag, sum(c.values()) / 4, t, c["promise_status"], c["evidence_status"],
             c["evidence_quality"], c["verification_timeline"], s))
    if not args.tag:
        A("| dedicated cascade (script 13, 4 epochs) | 0.6335 | 0.6061 | 0.8134 | 0.6863 | 0.4118 | 0.6225 | 100.0% |")
        A("| competition ensemble, 3 backbones x 5 folds | 0.6628 | 0.6384 | 0.8191 | 0.7132 | 0.4642 | 0.6545 | 94.2% |")
    A("")
    A("The two shared-encoder rows share every model weight, so their difference is the "
      "cost of enforcing the hierarchy alone. Rows one and three share encoder, "
      "folds and seed, so their difference is the cost of the formulation alone. "
      "Only the last row differs in ensembling.")
    A("")

    dest = os.path.join(OUT, "joint_multitask_control%s.md" % sfx)
    open(dest, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", dest, flush=True)
    print("\n".join(L))


if __name__ == "__main__":
    main()
