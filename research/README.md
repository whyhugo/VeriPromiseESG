# research/：NTCIR-19 論文的研究

這個資料夾放的是競賽之後為 NTCIR-19 論文（paper 80）做的研究：多任務集成、標籤階層的建模與
錯誤分析、重跑變異。競賽系統本身（訓練、推論、threshold tuning）在上一層的 `scripts/`，
競賽提交檔在 `submissions/`，三批 RunPod 實驗的原始紀錄在上一層的 `experiments/`。

## 目錄

```
research/
  paper/     最終稿、投稿版、LaTeX 原始檔、海報用圖、實驗紀錄（先讀 paper/README.md）
  scripts/   實驗與分析腳本，編號依時間先後
  output/    每支腳本產生的報告
  runpod/    RunPod 的環境設定與三批實驗的批次腳本（含全部參數）
  refs/      參考文獻清單與連結
```

## 執行前提

- 測試集 gold 標籤來自外部資料集 repo，多數腳本需要它：
  `git clone https://github.com/veripromiseesg/veripromiseesgdataset data/veripromiseesgdataset`
  （已在 `.gitignore`）
- 訓練類腳本（13、14 與 `scripts/train_baseline.py`）需要 CUDA GPU；分析類腳本只需 CPU。

## 腳本與報告

| 腳本 | 內容 | 報告 | 最終稿位置 |
|---|---|---|---|
| 05 | 用公開的 gold 為競賽提交檔評分 | `official_test_scoring.md` | — |
| 12 | 單獨的 evidence_quality 模型接在 evidence_status 後面，端到端的效果 | `end_to_end_gain.md` | — |
| 13 | 每個任務一個模型、拆開標籤階層的 cascade；三批實驗的 D、Dsub、Dm、F3、Fm 都用它訓練 | `dedicated_heads_full.md` | 訓練程式 |
| 14 | 共享編碼器四個分類頭，自由輸出與投影；第一、二批的 J、Jw 用它訓練 | `joint_multitask_control.md` | 訓練程式 |
| 15 | 每個任務一個模型、完整標籤集，一個對三個 backbone | `dedicated_ensemble_free.md` | — |
| 16 | 不依賴競賽權重的評估方式 | `independent_evaluation.{md,json}` | — |
| 17 | evidence_quality 的 oracle 拆解 | `headroom_decomposition.md` | — |
| 18 | 不同目標函數下的決策規則 | `decision_rule_objectives.md` | — |
| 20 | 訓練 epoch 數對各任務的影響 | `training_budget_curve.md` | — |
| 55 | 重算 6 頁投稿版的表格與 oracle | `camera_ready_checks.md` | 投稿版 |
| 56 | 第一批 RunPod 實驗的分析（需 numpy、torch） | `revision_runs.{md,json}` | 表 9 |
| 57 | 第二批 RunPod 實驗的分析（匯入腳本 56） | `batch2_runs.{md,json}` | §6.3 的 0.0099 |
| 58 | 第三批 RunPod 實驗的分析，最終稿主要數字的來源（匯入腳本 56、57） | `batch3_runs.{md,json}` | 表 2–8、10，§6 |
| 59 | 海報第 5 區的三張小圖（需 matplotlib） | `paper/poster/` | 海報 |

標「—」的是早期探索，結果沒有直接進最終稿。各批實驗的內容與指令見
[`paper/EXPERIMENT_LOG.md`](paper/EXPERIMENT_LOG.md)。
