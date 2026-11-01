"""Does the dedicated-head result generalise to all four subtasks?

S4 showed a single dedicated head scoring 0.7104 on Clear vs Not Clear against
0.6602 for the whole 3-backbone joint multi-task ensemble. If folding a subtask
into the shared four-head setup costs that much, the same should show up on the
other weak subtask, verification_timeline, which the competition system leaves at
0.6545 and the official LLM+RAG baseline at 0.4227.

This trains one dedicated classifier per subtask, each on the conditioning its
label definition implies, then composes them into a full submission with the
annotation hierarchy enforced by construction:

  promise_status        binary, all rows
  evidence_status       binary, trained on gold promise=Yes
  verification_timeline 4-way,  trained on gold promise=Yes
  evidence_quality      binary, trained on gold evidence=Yes

At inference the cascade uses *predicted* upstream labels, so promise=No forces
the other three to N/A and evidence!=Yes forces quality to N/A. Structural
consistency is therefore 100% by construction rather than by post-hoc repair,
which script 05 measured as costing 0.003-0.005.

Misleading is never predicted (2 training instances).

5-fold CV on train+val for out-of-fold estimates, test touched once.

Two switches turn the same script into the other runs of the formulation
comparison:

  --formulation full   one model per subtask, each trained on all rows over
                       its full label set including N/A (F3 of the revision
                       plan). Folds are those of script 14 (stratified by
                       evidence_quality with --split-seed), or with
                       --fold-stratify evidence_status those of
                       train_baseline.py, and the saved
                       probabilities use script 14's label order, so the same
                       free and projected decoding applies to both.
  --recipe submitted   the training recipe of scripts/train_baseline.py:
                       pooled output + dropout + linear head, AdamW, linear
                       warmup over 10% of steps, gradient clipping at 1.0,
                       fp16 or fp32 (--amp), and the epoch with the best
                       held-out fold Macro-F1 kept per subtask and fold.
                       The default, --recipe schedule, is the common schedule
                       of scripts 13 and 14 (OneCycle, bf16, last epoch).
"""
import argparse
import csv
import io
import os
import random
import sys
import time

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

TASKS = {
    "promise_status": {"labels": ["No", "Yes"], "cond": None},
    "evidence_status": {"labels": ["No", "Yes"], "cond": ("promise_status", "Yes")},
    "verification_timeline": {
        "labels": ["already", "within_2_years", "between_2_and_5_years",
                   "more_than_5_years"],
        "cond": ("promise_status", "Yes")},
    "evidence_quality": {"labels": ["Not Clear", "Clear"],
                         "cond": ("evidence_status", "Yes")},
}
# Script 14's label sets and order, for --formulation full.
FULL_TASKS = {
    "promise_status": {"labels": ["No", "Yes"], "cond": None},
    "evidence_status": {"labels": ["N/A", "No", "Yes"], "cond": None},
    "verification_timeline": {
        "labels": ["N/A", "already", "within_2_years", "between_2_and_5_years",
                   "more_than_5_years"], "cond": None},
    "evidence_quality": {"labels": ["N/A", "Not Clear", "Clear", "Misleading"],
                         "cond": None},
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


class DS(Dataset):
    def __init__(self, texts, ys, tok, maxlen):
        self.t, self.y, self.tok, self.m = texts, ys, tok, maxlen

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        e = self.tok(self.t[i], truncation=True, max_length=self.m,
                     padding="max_length", return_tensors="pt")
        return {k: v.squeeze(0) for k, v in e.items()}, torch.tensor(self.y[i])


class PooledHead(nn.Module):
    """The classifier of scripts/train_baseline.py for a single task."""

    def __init__(self, model_name, nlab, dropout):
        from transformers import AutoModel
        super().__init__()
        # Erlangshen DeBERTa-v2 ships fp16 weights; fp32 like train_baseline.
        self.encoder = AutoModel.from_pretrained(model_name).float()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.config.hidden_size, nlab)

    def forward(self, input_ids, attention_mask, **_):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = getattr(out, "pooler_output", None)
        if pooled is None:
            pooled = out.last_hidden_state[:, 0]
        return self.head(self.drop(pooled))


def predict(mdl, tok, txts, nlab, maxlen, bs, amp):
    dle = DataLoader(DS(txts, [0] * len(txts), tok, maxlen), batch_size=bs * 2)
    ps = []
    mdl.eval()
    with torch.no_grad():
        for enc, _ in dle:
            enc = {k: v.to("cuda") for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=amp or torch.float32,
                                    enabled=amp is not None):
                lg = mdl(**enc)
                lg = getattr(lg, "logits", lg).float()
            ps.append(torch.softmax(lg, -1).cpu().numpy())
    return np.concatenate(ps) if ps else np.zeros((0, nlab))


def class_weights(tr_y, nlab):
    cnt = np.bincount(tr_y, minlength=nlab).astype(float)
    return torch.tensor(len(tr_y) / (nlab * np.maximum(cnt, 1)),
                        dtype=torch.float32, device="cuda")


def run_fold(tr_txt, tr_y, val_txt, val_y, te_txt, nlab, model_name, maxlen,
             epochs, bs, lr):
    """Common schedule: OneCycle, bf16, last epoch. Returns (val, test, epoch)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=nlab).to("cuda")
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=0.01)
    dl = DataLoader(DS(tr_txt, tr_y, tok, maxlen), batch_size=bs, shuffle=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(1, len(dl) * epochs), pct_start=0.1)
    lossf = nn.CrossEntropyLoss(weight=class_weights(tr_y, nlab))
    scaler = torch.amp.GradScaler("cuda")
    mdl.train()
    for _ in range(epochs):
        for enc, y in dl:
            enc = {k: v.to("cuda") for k, v in enc.items()}
            y = y.to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(mdl(**enc).logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    outs = [predict(mdl, tok, t, nlab, maxlen, bs, torch.bfloat16)
            for t in (val_txt, te_txt)]
    del mdl
    torch.cuda.empty_cache()
    return outs[0], outs[1], epochs


def run_fold_submitted(tr_txt, tr_y, val_txt, val_y, te_txt, nlab, model_name,
                       maxlen, epochs, bs, lr, amp, warmup=0.10, clip=1.0,
                       dropout=0.10):
    """Recipe of scripts/train_baseline.py; keeps the epoch with the best
    Macro-F1 on the held-out fold. Returns (val, test, best epoch)."""
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = PooledHead(model_name, nlab, dropout).to("cuda")
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=0.01)
    dl = DataLoader(DS(tr_txt, tr_y, tok, maxlen), batch_size=bs, shuffle=True)
    total = len(dl) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
    lossf = nn.CrossEntropyLoss(weight=class_weights(tr_y, nlab))
    scaler = torch.amp.GradScaler("cuda", enabled=amp is not None)
    best, best_ep, best_state = -1.0, 0, None
    for ep in range(1, epochs + 1):
        mdl.train()
        for enc, y in dl:
            enc = {k: v.to("cuda") for k, v in enc.items()}
            y = y.to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp or torch.float32,
                                    enabled=amp is not None):
                loss = lossf(mdl(**enc).float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
        pv = predict(mdl, tok, val_txt, nlab, maxlen, bs, amp)
        f1 = f1_score(val_y, pv.argmax(1), labels=list(range(nlab)),
                      average="macro", zero_division=0)
        if f1 > best:
            best, best_ep = f1, ep
            best_state = {k: v.detach().to("cpu", copy=True)
                          for k, v in mdl.state_dict().items()}
        print("    epoch %d val macro-F1 %.4f" % (ep, f1), flush=True)
    mdl.load_state_dict(best_state)
    outs = [predict(mdl, tok, t, nlab, maxlen, bs, amp) for t in (val_txt, te_txt)]
    del mdl, best_state
    torch.cuda.empty_cache()
    return outs[0], outs[1], best_ep


def decode_full(test_prob, i):
    """Free argmax and the projection of script 14 (as in script 56), for
    --formulation full."""
    lab = {t: FULL_TASKS[t]["labels"] for t in FULL_TASKS}
    p = {t: test_prob[t][i] for t in FULL_TASKS}
    row = {t: lab[t][int(p[t].argmax())] for t in FULL_TASKS}
    free = dict(row)

    def best_non_na(t):
        return next(lab[t][o] for o in np.argsort(-p[t]) if lab[t][o] != "N/A")
    if row["promise_status"] == "No":
        row.update({t: "N/A" for t in FULL_TASKS if t != "promise_status"})
    else:
        if row["verification_timeline"] == "N/A":
            row["verification_timeline"] = best_non_na("verification_timeline")
        if row["evidence_status"] == "N/A":
            row["evidence_status"] = "Yes"
    if row["evidence_status"] != "Yes":
        row["evidence_quality"] = "N/A"
    elif row["evidence_quality"] == "N/A":
        row["evidence_quality"] = best_non_na("evidence_quality")
    return free, row


def official(gold_rows, pred_map):
    tot, comp = 0.0, {}
    for f, w in FIELDS:
        y = [na(r[f]) for r in gold_rows]
        p = [na(pred_map[r["id"]][f]) for r in gold_rows]
        m = f1_score(y, p, average="macro", zero_division=0)
        comp[f] = m
        tot += w * m
    return tot, comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hfl/chinese-roberta-wwm-ext-large")
    ap.add_argument("--base-sub", default="ens_3way_tuned.csv")
    ap.add_argument("--maxlen", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=SEED,
                    help="initialisation seed; fold k of task t uses seed + 10*t + k")
    ap.add_argument("--split-seed", type=int, default=SEED,
                    help="fold split seed, kept fixed while --seed varies")
    ap.add_argument("--tag", default="",
                    help="suffix for output files, so runs do not overwrite each other")
    ap.add_argument("--out-dir", default=CACHE,
                    help="where per-fold and final probabilities are written")
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test: keep only the first N train+val and test rows")
    ap.add_argument("--formulation", choices=["cascade", "full"], default="cascade",
                    help="cascade: conditional training and decoding (D); full: "
                         "every task on all rows with N/A as a class (F3)")
    ap.add_argument("--recipe", choices=["schedule", "submitted"], default="schedule",
                    help="schedule: OneCycle, bf16, last epoch; submitted: the "
                         "train_baseline recipe with best-epoch selection")
    ap.add_argument("--amp", choices=["fp16", "none"], default="fp16",
                    help="--recipe submitted only; none trains in fp32 (DeBERTa)")
    ap.add_argument("--fold-stratify", choices=["evidence_quality", "evidence_status"],
                    default="evidence_quality",
                    help="evidence_quality: script 14's folds (full) and per-task "
                         "folds (cascade); evidence_status: train_baseline.py's folds "
                         "for both")
    args = ap.parse_args()
    tasks = TASKS if args.formulation == "cascade" else FULL_TASKS
    amp = torch.float16 if args.amp == "fp16" else None
    sfx = "_" + args.tag if args.tag else ""
    os.makedirs(args.out_dir, exist_ok=True)

    trv = load("vpesg4k_train_1000") + load("vpesg4k_val_1000")
    te = load("vpesg4k_test_2000.csv")
    if args.limit:
        trv, te = trv[:args.limit], te[:args.limit]
    te_txt = [r["data"] or "" for r in te]
    base = {r["id"]: dict(r) for r in
            csv.DictReader(open(os.path.join(SUBS, args.base_sub), encoding="utf-8-sig"))}

    test_prob = {}
    oof_prob = {}
    oof_report = {}

    # --formulation full trains on every row, so it uses script 14's folds,
    # or with --fold-stratify evidence_status those of train_baseline.py. With
    # evidence_status the cascade keeps each row in its train_baseline fold, so
    # all three formulations hold out the same rows.
    if args.fold_stratify == "evidence_status":
        strat = np.array([na(r["evidence_status"]) for r in trv])
    else:
        strat = np.array([FULL_TASKS["evidence_quality"]["labels"].index(
            na(r["evidence_quality"])) if na(r["evidence_quality"]) in
            FULL_TASKS["evidence_quality"]["labels"] else 0 for r in trv])
    shared_folds = list(StratifiedKFold(
        n_splits=args.folds, shuffle=True, random_state=args.split_seed
    ).split(np.zeros(len(trv)), strat))
    fold_of = np.zeros(len(trv), dtype=int)
    for k, (_, ib) in enumerate(shared_folds):
        fold_of[ib] = k
    best_epochs = {}

    for t_idx, (task, spec) in enumerate(tasks.items()):
        labels = spec["labels"]
        pool, pool_idx = [], []
        for j, r in enumerate(trv):
            if spec["cond"]:
                cf, cv = spec["cond"]
                if na(r[cf]) != cv:
                    continue
            v = na(r[task])
            if v in labels:
                pool.append(r)
                pool_idx.append(j)
        txt = [r["data"] or "" for r in pool]
        y = np.array([labels.index(na(r[task])) for r in pool])
        print("[%s] pool %d  dist %s" % (task, len(pool),
                                         dict(zip(labels, np.bincount(y, minlength=len(labels))))),
              flush=True)

        oof = np.zeros((len(pool), len(labels)))
        tp = np.zeros((len(te), len(labels)))
        if args.formulation == "full":
            assert len(pool) == len(trv)
            folds = shared_folds
        elif args.fold_stratify == "evidence_status":
            pf = fold_of[pool_idx]
            folds = [(np.where(pf != k)[0], np.where(pf == k)[0])
                     for k in range(args.folds)]
        else:
            folds = StratifiedKFold(n_splits=args.folds, shuffle=True,
                                    random_state=args.split_seed).split(
                                        np.zeros(len(pool)), y)
        best_epochs[task] = []
        for k, (ia, ib) in enumerate(folds):
            # One file per task and fold, so a pod that dies mid-run resumes.
            fold_path = os.path.join(args.out_dir, "dedicated%s_%s_fold%d.npz" % (sfx, task, k))
            if os.path.exists(fold_path):
                z = np.load(fold_path)
                pv, pt = z["oof"], z["test"]
                ep = int(z["epoch"]) if "epoch" in z else args.epochs
                print("  [%s] fold %d/%d loaded" % (task, k + 1, args.folds), flush=True)
            else:
                set_seed(args.seed + 10 * t_idx + k)
                t0 = time.time()
                fold_args = ([txt[i] for i in ia], y[ia], [txt[i] for i in ib], y[ib],
                             te_txt, len(labels), args.model, args.maxlen,
                             args.epochs, args.bs, args.lr)
                if args.recipe == "submitted":
                    pv, pt, ep = run_fold_submitted(*fold_args, amp=amp)
                else:
                    pv, pt, ep = run_fold(*fold_args)
                np.savez(fold_path, val_idx=ib, oof=pv, test=pt, epoch=ep)
                print("  [%s] fold %d/%d, epoch %d, %.1f min"
                      % (task, k + 1, args.folds, ep, (time.time() - t0) / 60),
                      flush=True)
            best_epochs[task].append(ep)
            oof[ib] = pv
            tp += pt / args.folds
        test_prob[task] = tp
        oof_prob[task] = (np.array([r["id"] for r in pool]), oof)
        oof_f1 = f1_score(y, oof.argmax(1), labels=list(range(len(labels))),
                          average="macro", zero_division=0)
        oof_report[task] = oof_f1
        print("[%s] OOF macro-F1 %.4f" % (task, oof_f1), flush=True)

    np.savez(os.path.join(args.out_dir, "dedicated_heads_probs%s.npz" % sfx),
             te_ids=np.array([r["id"] for r in te]),
             **{"test_" + k: v for k, v in test_prob.items()},
             **{"oof_ids_" + k: v[0] for k, v in oof_prob.items()},
             **{"oof_" + k: v[1] for k, v in oof_prob.items()},
             **{"epochs_" + k: np.array(v) for k, v in best_epochs.items()})

    # ---- compose with the hierarchy enforced by construction ----
    pm, pm_free = {}, {}
    for i, r in enumerate(te):
        rid = r["id"]
        if args.formulation == "full":
            pm_free[rid], pm[rid] = decode_full(test_prob, i)
            pm[rid]["id"] = rid
            continue
        ps = TASKS["promise_status"]["labels"][int(test_prob["promise_status"][i].argmax())]
        row = {"id": rid, "promise_status": ps}
        if ps == "No":
            row.update({"verification_timeline": "N/A", "evidence_status": "N/A",
                        "evidence_quality": "N/A"})
        else:
            row["verification_timeline"] = TASKS["verification_timeline"]["labels"][
                int(test_prob["verification_timeline"][i].argmax())]
            es = TASKS["evidence_status"]["labels"][
                int(test_prob["evidence_status"][i].argmax())]
            row["evidence_status"] = es
            row["evidence_quality"] = (
                TASKS["evidence_quality"]["labels"][
                    int(test_prob["evidence_quality"][i].argmax())]
                if es == "Yes" else "N/A")
        pm[rid] = row

    sub_path = (os.path.join(args.out_dir, "dedicated_heads%s.csv" % sfx) if args.tag
                else os.path.join(SUBS, "dedicated_heads.csv"))
    with open(sub_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id"] + [k for k, _ in FIELDS])
        w.writeheader()
        for r in te:
            w.writerow({k: pm[r["id"]].get(k, "") for k in ["id"] + [k for k, _ in FIELDS]})

    L = []
    A = L.append
    A("# Dedicated heads for all four subtasks (%s, recipe %s)"
      % (args.formulation, args.recipe))
    A("")
    A("Generated by `research/scripts/13_dedicated_heads_full.py`. Encoder `%s`, "
      "%d-fold CV on train+val, %d epochs, lr %g, split seed %d, "
      "initialisation seed %d; test touched once. Each head is trained on the "
      "conditioning its label definition implies; the cascade at inference uses "
      "predicted upstream labels, so the annotation hierarchy holds by "
      "construction." % (args.model, args.folds, args.epochs, args.lr,
                         args.split_seed, args.seed))
    A("")
    A("| subtask | OOF macro-F1 | epoch per fold |")
    A("|---|---:|---|")
    for t, v in oof_report.items():
        A("| `%s` | %.4f | %s |" % (t, v, " ".join(map(str, best_epochs[t]))))
    A("")

    tot0, c0 = official(te, base)
    tot1, c1 = official(te, pm)
    A("`overall` is the unweighted mean of the four task Macro-F1 scores (the "
      "paper's metric); `total` is the competition weighting.")
    A("")
    A("**overall (unweighted): %.4f**" % (sum(c1.values()) / 4))
    if pm_free:
        A("")
        A("Free argmax, before projection (overall, unweighted): %.4f"
          % (sum(official(te, pm_free)[1].values()) / 4))
    A("")
    A("| system | total | PS (.20) | ES (.30) | EQ (.35) | VT (.15) |")
    A("|---|---:|---:|---:|---:|---:|")
    A("| official LLM w/o RAG | 0.4956 | 0.7298 | 0.5969 | 0.3549 | 0.3090 |")
    A("| official LLM w/ RAG | 0.5111 | 0.7152 | 0.5958 | 0.3599 | 0.4227 |")
    A("| competition ensemble `%s` | %.4f | %.4f | %.4f | %.4f | %.4f |"
      % (args.base_sub, tot0, c0["promise_status"], c0["evidence_status"],
         c0["evidence_quality"], c0["verification_timeline"]))
    A("| **dedicated heads (this work)** | **%.4f** | %.4f | %.4f | %.4f | %.4f |"
      % (tot1, c1["promise_status"], c1["evidence_status"],
         c1["evidence_quality"], c1["verification_timeline"]))
    A("| delta | **%+.4f** | %+.4f | %+.4f | %+.4f | %+.4f |"
      % (tot1 - tot0, c1["promise_status"] - c0["promise_status"],
         c1["evidence_status"] - c0["evidence_status"],
         c1["evidence_quality"] - c0["evidence_quality"],
         c1["verification_timeline"] - c0["verification_timeline"]))
    A("")

    bad = 0
    for r in te:
        p = pm[r["id"]]
        if p["promise_status"] == "No":
            if any(p[k] != "N/A" for k in ["verification_timeline", "evidence_status",
                                           "evidence_quality"]):
                bad += 1
        elif p["evidence_status"] != "Yes" and p["evidence_quality"] != "N/A":
            bad += 1
    A("Structural consistency rate: **%.1f%%** (%d violations of %d), against "
      "94.2%% for the competition ensemble."
      % (100.0 * (len(te) - bad) / len(te), bad, len(te)))
    A("")

    dest = os.path.join(OUT, "dedicated_heads_full%s.md" % sfx)
    open(dest, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", dest, flush=True)
    print("\n".join(L))


if __name__ == "__main__":
    main()
