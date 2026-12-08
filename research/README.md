# research/：NTCIR-19 論文與相關研究

這個資料夾放的是競賽之後為 NTCIR-19 論文做的研究。競賽系統本身（訓練、推論、
threshold tuning）在上一層的 `scripts/`，競賽提交檔在 `submissions/`。

研究過程中分出三條線，**A 是已定稿的 NTCIR-19 論文**：

| 線 | 主題 | 狀態 | 主要位置 |
|---|---|---|---|
| A | 多任務集成、標籤階層的建模與錯誤分析、重跑變異 | 已定稿（paper 80，最終稿 8 頁） | `paper/` |
| B | VeriPromiseESG4K 與 ML-Promise 的分布比較 | 早期方向，已停 | 腳本 01–04 |
| C | `evidence_quality` 為何特別難、子句層級跨度標註、棄權 | 另一篇草稿，未投稿 | `diagnosis/` |

## 目錄

```
research/
  paper/        A 線：最終稿、投稿版、LaTeX 原始檔、海報用圖、修稿紀錄（先讀 paper/README.md）
  diagnosis/    C 線：中文草稿、進度報告、內部審閱、給新讀者的 context_for_reviewers.md
  scripts/      全部實驗腳本，編號依時間先後，三條線混在一起（對照見下表）
  output/       每支腳本產生的報告，檔名見下表
  artifacts/    LLM API 回應快取（s26、s35、s36、s40、s43、s44 對應腳本編號）
  data/         TWSE 公司資料、ML-Promise 參考數字與原始資料
  refs/         參考文獻清單與取得連結（PDF 不放在 repo）
  runpod/       RunPod GPU 環境的設定與批次實驗腳本
```

`scripts/` 與 `output/` 沒有依線拆開，因為每支腳本用相對於自己的路徑讀寫資料，搬動
會讓它們失效。

## 執行前提

- 測試集 gold 標籤來自外部 clone `data/veripromiseesgdataset/`（已在 `.gitignore`），
  多數腳本需要它：
  `git clone https://github.com/veripromiseesg/veripromiseesgdataset data/veripromiseesgdataset`
- 訓練類腳本需要 CUDA GPU；本機（macOS）只能跑評分與分析類腳本。

## 腳本與報告對照

### A 線：論文用到的（05–20 的「論文位置」指 6 頁投稿版）

| 腳本 | 問題 | 報告 | 論文位置 |
|---|---|---|---|
| 05 | 用公開的 gold 為提交檔評分 | `official_test_scoring.md` | — |
| 12 | 單獨的 EQ head 接在 ES 後面，端到端值多少 | `end_to_end_gain.md` | — |
| 13 | 四個任務各自一個模型、條件式 cascade | `dedicated_heads_full.md` | Table 5「factorized」 |
| 14 | 共享 encoder 四 head，自由輸出與投影 | `joint_multitask_control.md` | Table 5「joint label」 |
| 15 | 獨立模型、完整標籤集、1 對 3 個 backbone | `dedicated_ensemble_free.md` | — |
| 16 | 不依賴競賽權重的評估方式 | `independent_evaluation.{md,json}` | Table 3 |
| 17 | `evidence_quality` 的 oracle 拆解 | `headroom_decomposition.md` | §6.4 oracle |
| 18 | 不同目標函數下的決策規則 | `decision_rule_objectives.md` | — |
| 20 | 訓練 epoch 數對各任務的影響 | `training_budget_curve.md` | —（修稿關鍵，見 `paper/REVISION_PLAN.md`） |
| 55 | 修稿用：重算投稿版的表格與 oracle（raw 與 tuned 兩版），純 Python | `camera_ready_checks.md` | 投稿版 |
| 56 | 修稿第一批：三個 seed 的各架構、同成員數集成、消融、OOF 互補性與 bootstrap（需 numpy、torch） | `revision_runs.{md,json}` | 最終稿表 9 |
| 57 | 修稿第二批：五個 seed 的各架構、不同訓練配方的比較（需 numpy、torch；匯入腳本 56 的計分） | `batch2_runs.{md,json}` | 最終稿 §6.3 提到的「earlier gain 0.0099」 |
| 58 | 修稿第三批（RTX 4090）：最終稿主要結果的全部數字（需 numpy、torch；匯入腳本 56、57） | `batch3_runs.{md,json}` | 最終稿表 2–8、10，§6 |
| 59 | 海報第 5 區的三張小圖（需 matplotlib） | `paper/poster/poster_panel_{a,b,c}.{pdf,png}` | 海報 |

### B 線：ML-Promise 比較

| 腳本 | 報告 |
|---|---|
| 01 | （產生 `data/company_metadata.csv`） |
| 02 | `step12_distribution_comparison.md`、`industry_comparison.csv`、`marketcap_comparison.csv` |
| 03 | `mlpromise_inventory.md` |
| 04 | `matched_company_drift.md` |

### C 線：診斷、跨度、棄權

| 腳本 | 報告 |
|---|---|
| 06 | `span_coverage.md` |
| 07 | `e3_gold_span_upper_bound.md` |
| 08 | `s1s2_diagnostics.md` |
| 09 | `s1_semantic_relatedness.md` |
| 10 | `s4_feature_fusion.md` |
| 11 | `misleading_zeroshot.md` |
| 19 | `llm_augmentation.md` |
| 21 | （沒有獨立報告，結果寫在 `diagnosis/progress_report_2026-08-27.*`） |
| 22 | `llm_vote_weights.md` |
| 23–25 | （沒有獨立報告，結果寫在 `diagnosis/progress_report_2026-08-27.*`） |
| 26 | `frontier_api_ceiling.md` |
| 27 | `span_clean_redo.md` |
| 28 | `span_extraction_feasibility.md` |
| 29 | `divergence_analysis.md` |
| 30 | `divergence_adjudication_sample.md`（人工判讀表單，尚未有人判讀） |
| 31 | `annotation_consistency.md` |
| 32 | `clause_tagger_{promise,evidence}_string.md` |
| 33 | `divergence_significance.md` |
| 34 | `guideline_criteria_test.md` |
| 35 | `explanation_probe.md` |
| 36 | `locate_then_judge.md` |
| 37 | `llm_span_baseline.md` |
| 38 | `selective_prediction.md` |
| 39 | `cross_subtask_control.md` |
| 40 | `criterion_decomposition.md` |
| 41 | `coder_validation.md` |
| 42 | `tagger_ablation_{promise,evidence}_string.md` |
| 43 | `open_model_replication.md` |
| 44 | `self_ref_confidence.md` |
| 45 | `unselected_comparison.md` |
| 46 | `joint_abstention.md` |
| 47 | `scoring_convention.md` |
| 48 | `verdict_stratified_check.md` |
| 49 | `operationalisation_check.md` |
| 50 | `example_paragraphs.md` |
| 51 | `subtask_difficulty.md` |
| 52 | `test3_seed_stability.md` |
| 53 | `missingness_check.md` |
| 54 | `span_alignment_audit.md` |
| `probe_groups.py` | 34、40、43、48–50 共用的段落分組定義 |
