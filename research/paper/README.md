# NTCIR-19 論文：投稿版、審稿意見與修稿

〈TEAM\_10671 at the NTCIR-19 AI CUP-VeriPromise ESG Track: A Multi-Task Ensemble
for Traditional Chinese ESG Promise Verification〉的正式投稿版、Overleaf 原始檔與
審稿意見。修稿計畫見 [`REVISION_PLAN.md`](REVISION_PLAN.md)。

`research/diagnosis/` 底下的 `paper_draft_zh_*.tex` 是另一個方向的草稿（標註規範的
診斷），**不是**這篇投稿論文的前身，修稿時不要從那裡搬內容。

## 檔案

| 路徑 | 內容 | 來源 |
|---|---|---|
| `submitted/NTCIR-19_paper_80.pdf` | 正式繳交的 6 頁 PDF（paper id 80），**凍結，不要修改** | 待整理文件/ |
| `submitted/TEAM_10671_ESG永續承諾驗證競賽_技術文件.pdf` | 競賽正式繳交的技術文件（15 頁，中文）；原本放在 `research/refs/TEAM_10671_competition_report_zh.pdf`，已移到這裡 | 待整理文件/ |
| `src/main.tex` | Overleaf 原始檔，2026-10-24 匯出；內容與投稿 PDF 一致 | `VeriPromiseESG___NTCIR___19.zip` |
| `src/ntcirsample.bib` | Overleaf 上的 bib | 同上 |
| `src/figures/drawio_architecture.pdf` | 投稿版 Figure 1 實際使用的圖 | 同上 |
| `src/figures/architecture.{pdf,png}` | 較早的架構圖，`main.tex` 沒有引用 | 同上 |
| `reviews/*.docx` | 三位委員的評語與修改建議（原檔） | ~/Downloads |
| `reviews/reviews.md` | 上面那份的逐字轉錄 | 本次整理 |
| `reviews/internal/codex_review_2026-08-31.md` | 投稿前對 622 行早期版本的內部審閱 | `reports.zip` 的 `codex_review2.md` |
| `template/NTCIR-19_template.tex` | 主辦方的 NTCIR-19 範本 | 原 `research/reports/` |

## 整理時捨棄的重複檔

`待整理文件/` 裡下列檔案與 repo 既有檔案內容相同（多半只差 CRLF 換行），沒有再複製：

- `reports.zip` 的 `NTCIR-19.tex`：與 `src/main.tex` 相同（只差 CRLF）
- `reports.zip` 的 `ntcirsample.bib`：與 `src/ntcirsample.bib` 只差幾行註解
- `reports.zip` 的 `figures/architecture.{pdf,png}`：與 `src/figures/` 相同
- `reports.zip` 的其餘報告與草稿：與 `research/diagnosis/`（原 `research/reports/`）相同（只差 CRLF）

`reports.zip` 中唯一的新檔 `codex_review2.md` 已放到 `reviews/internal/codex_review_2026-08-31.md`。它審的是
622 行的較早版本，多數意見已在投稿版處理，但第 7、8 點（缺 ablation、缺
backbone 互補分析）仍未解決，且與委員 C 的意見重疊。

## 投稿版每個數字的出處

| 論文位置 | 數字 | 出處 |
|---|---|---|
| Table 3、Table 6 | 三個系統的 test 分數、EQ 混淆矩陣（腳本 55 也重算並一致） | `submissions/{roberta_large_cv5_ensemble,ens_3way_tuned,ens_3way_raw}.csv`，`research/scripts/16_independent_evaluation.py`；`codex_review2.md` 已逐位核對 |
| Table 4 | 單一 backbone 5-fold CV | `reports/competition_report.md` 第 190 行附近（競賽期訓練，原始實驗目錄不在 repo） |
| Table 5 joint label | 0.6066 | `research/scripts/14_joint_multitask_control.py` 的 "projected onto feasible set" 列 |
| Table 5 factorized | 0.6335 | `research/scripts/13_dedicated_heads_full.py`（dedicated cascade） |
| Table 6 | EQ 混淆矩陣 | `ens_3way_raw.csv`（投稿系統） |
| §6.4 oracle | 0.4642 → 0.5796，232 列，recall 0.514 | `research/scripts/17_headroom_decomposition.py`，**用的是 `ens_3way_tuned.csv`**。投稿系統（raw）的對應值見腳本 55：0.4617 → 0.5711（+0.1094），247 列（121 + 126），recall 0.534；若預測為 N/A 的列不補 Clear，增益為 +0.0895 |
| §6.6 | OOF +0.0091 | `scripts/tune_thresholds.py`。這是競賽加權值；修稿版改用不加權的 overall Macro-F1，0.6523 → 0.6624，由 `../experiments/ens_3way_bias.json` 各任務 before/after 的平均算出（in-sample） |
| Table 7 | bootstrap 區間 | 原始腳本已遺失；`research/scripts/55_camera_ready_checks.py` 重算，點估計相同，區間差距在 0.0004 內 |

## 修稿版新增數字的出處

全部由 `research/scripts/56_revision_runs.py` 產生，輸出 `research/output/revision_runs.{md,json}`。
輸入是 `experiments/rev_s{42,13,77}/`（RunPod RTX 4090，`research/runpod/run_seed.sh`，
gitignored）、`../experiments/` 的三個原始 5-fold 目錄（TITAN RTX）與 `submissions/`。

| 論文位置 | 數字 | 出處（`revision_runs.md` 的小節） |
|---|---|---|
| §5 硬體段落 | seed 42 重跑 +0.0012 [−0.0074, +0.0102] | §2 |
| §6.2 seed 段落 | OOF 0.6451 ± 0.0092，test 0.6514 ± 0.0012 | §2 |
| Table 5 與 §6.3 文字 | J（free、projected）、D 三 seed 平均 ± 標準差；D − J proj +0.0094 [+0.0006, +0.0183]；各 seed 差距；Jw −0.0014 | §1。舊版的 0.6066／0.6335 是 4 epochs、fold seed 20260824 的預跑 |
| Table（ensembles）上半與 §6.4 文字 | 5／15 成員的 test 分數與差距 | §3 |
| Table（ensembles）下半與 §6.4 文字 | phi、不一致率、any-correct、投票 Macro-F1、同 seed 重跑的不一致率 | §5 |
| Table（ablation）與文字 | A1、單一 fold、A3、C 與各步差距 | §4 |
| §6.2 fold 標準差 | 0.0205、0.0225、0.0234（四題平均，樣本標準差；舊版是競賽加權的 0.0165 等） | `../experiments/*/cv_summary.json` 的 per_field per_fold |
| Table 5、§6.3 文字、摘要、貢獻、Limitations 第五點、結論 | 五 seed 的 J／F3／D、投稿配方下的 C 對 Dsub、三 backbone Dsub、各差距與區間；提交系統 SCR 96.0% | 腳本 57，`research/output/batch2_runs.md` §1–3（輸入 `experiments/b2_p*/`，由 `research/runpod/pull_from_hf.sh` 從 HF 取回） |
| Table 4（CV，單欄、四位小數） | 各 backbone 各任務的 fold 平均 | `../experiments/*/cv_summary.json` 的 per_field macro_f1_mean |
| §5 截斷比例 | 4.9%／5.0%（RoBERTa、MacBERT），5.7%／6.1%（DeBERTa） | 各 tokenizer 對 train+val 與 test 的實際 token 數（含特殊符號）> 384 |
| Table 5 投稿配方段的「Shared encoder, projected」、§6.3 的 0.6414→0.6492 | C 投影後 0.6492 ± 0.0020；Dsub − C proj +0.0009 | 腳本 57 §4a；0.6414、0.6508 是前三個 seed 的 J proj、D（腳本 56 §1） |
| §6.4 cascade oracle、錯誤重疊（143/147 等） | 0.1376／0.0970／0.0563／0.1666；投稿配方 0.1402 等 | 腳本 57 §4b、§4c |
| Table 10 區間 | [−0.0046, +0.0113]、[−0.0238, +0.0009]、[−0.0017, +0.0176] | 腳本 57 §4d（與其他表同一個 bootstrap 實作） |
| Table（propagation）與 §6.6 文字、摘要、結論 | 各層 gate 錯誤與 content 錯誤的拆分、gold 上游當 gate 的 oracle 增益 | 腳本 55，`camera_ready_checks.md` 的「Error propagation」小節 |
