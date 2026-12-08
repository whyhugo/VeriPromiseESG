# 實驗紀錄：三批 RunPod 實驗

競賽後為論文在 RunPod 上跑的三批實驗。每批的指令與參數在 `research/runpod/`，原始紀錄在
`experiments/`，分析腳本與輸出在 `research/scripts/`、`research/output/`。最終稿的主要數字來自第三批。

所有 run 的 fold 切分都固定用 split seed 42，只換初始化 seed。測試集 gold 標籤來自
`data/veripromiseesgdataset/`（見 `research/README.md`）。

## 代號

| 代號 | 模型 | 程式 |
|---|---|---|
| C | 共享編碼器、四個分類頭，競賽系統的訓練設定（main recipe） | `scripts/train_baseline.py` |
| J | 共享編碼器，one-cycle 學習率、取最後一個 epoch、四個 loss 不加權（common schedule） | 腳本 14 |
| Jw | 同 J，但 loss 依競賽權重 0.20／0.30／0.35／0.15 加權 | 腳本 14 `--loss-weights` |
| F3 | 每個任務一個編碼器、全部 2,000 列、N/A 當作一類、投影解碼（common schedule） | 腳本 13 `--formulation full` |
| D | 拆開標籤階層的條件式 cascade（common schedule） | 腳本 13 |
| Dsub | 同 D，但用 main recipe 訓練（每個任務各自挑 epoch） | 腳本 13 `--recipe submitted` |
| Fm | 同 F3，但用 main recipe | 腳本 13 `--formulation full --recipe submitted` |
| Dm | 同 Dsub，fold 改成和 C 相同（依 evidence_status 分層） | 腳本 13 `--recipe submitted --fold-stratify evidence_status` |
| A1 | 只用官方 train 1,000 列，用官方 val 挑 epoch | `train_baseline.py` |
| A3 | 合併 2,000 列訓練單一模型，epoch 數取 C 各 fold 最佳 epoch 的中位數 | `train_baseline.py --full-train` |

main recipe：RoBERTa 與 MacBERT 學習率 4e-5、batch 16、FP16；DeBERTa 學習率 2e-5、batch 8、
FP32；15 epochs、10% warmup、gradient clipping 1.0、weight decay 0.01、balanced class weight、
最長 384 tokens。

## 第一批（2026-10-29 至 10-30）

- **硬體**：三個 RTX 4090 pod，每個 pod 一個初始化 seed（42、13、77）。
- **指令**：`research/runpod/run_seed.sh <seed>`（seed 42 加 `--with-jw`）。
- **內容**：RoBERTa 的 J、D、C、A1、A3，以及 seed 42 的 Jw。
- **原始紀錄**：`experiments/rev_s{42,13,77}/`。
- **分析**：腳本 56 → `research/output/revision_runs.{md,json}`。
- **用在最終稿**：表 9（訓練資料與 fold 平均的消融：A1 0.6082 → 單一 fold 0.6273 → A3 0.6378 → 五 fold 平均 0.6514）。

## 第二批（2026-10-31）

- **硬體**：五個 RunPod pod，`research/runpod/run_batch2.sh <1-5>`。
- **內容**：

  | part | run |
  |---|---|
  | 1 | Dsub DeBERTa s42 |
  | 2 | J、D、F3 s101；Dsub MacBERT s42 |
  | 3 | J、D、F3 s202；Dsub RoBERTa s42 |
  | 4 | F3 s42、s13；Dsub RoBERTa s13 |
  | 5 | F3 s77；Dsub RoBERTa s77 |

- **原始紀錄**：`experiments/b2_p{1..5}/`。
- **分析**：腳本 57 → `research/output/batch2_runs.{md,json}`。
- **結果**：common schedule、五個 seed 下，D − J（投影）= +0.0099 [+0.0019, +0.0183]，
  差距全部來自「每個任務一個編碼器」（F3 − J +0.0101），條件式訓練與 cascade 沒有貢獻。
  這個差距在 main recipe 下不成立（第三批），最終稿 §6.3 只用一句話交代。

## 第三批（2026-11-01）

- **硬體**：一個 6 × RTX 4090 的 pod，每張 GPU 跑一個 part；收尾時用閒置的 GPU 加跑 part 8–12。
- **目的**：所有架構都用 main recipe、同一組 fold、五個 seed 比較；MacBERT 與 DeBERTa 也在
  RTX 4090 上重跑，讓三模型集成與 RoBERTa 多 seed 的比較都在同一種 GPU 上；存下每個 fold
  的 out-of-fold 機率，以便在 4090 上重做調門檻。
- **指令**：

  | part | run | 腳本 |
  |---|---|---|
  | 1 | Dm DeBERTa s42 | `run_batch3.sh 1` |
  | 2 | C DeBERTa s42、s13 | `run_batch3.sh 2` |
  | 3 | Fm s42、s13、s77；C RoBERTa s101 | `run_batch3.sh 3` |
  | 4 | Fm s101、s202；C RoBERTa s202；C MacBERT s42、s13、s77 | `run_batch3.sh 4` |
  | 5 | Dm RoBERTa s42、s13、s77；Dm MacBERT s42 | `run_batch3.sh 5` |
  | 6 | Dm RoBERTa s101、s202；C DeBERTa s77 | `run_batch3.sh 6` |
  | 7 | C RoBERTa s42、s13、s77 重跑（第一批沒有存 OOF 機率） | `run_batch3_rerun.sh` |
  | 8、9 | Dm MacBERT s13、s77 | `run_batch3_extra.sh` |
  | 10、11 | C MacBERT s101、s202 | `run_batch3_more.sh` |
  | 12 | C RoBERTa s42，與 part 7 的 s42 同一個指令再跑一次 | `run_batch3_more.sh` |

  part 1–6 由 `run_batch3_all.sh` 同時啟動，`run_batch3_finish.sh` 負責排程 part 7 與上傳。
- **原始紀錄**：`experiments/b3_p{1..12}/`。每個 run 有 config、各 fold 的 metrics 與訓練歷程、
  驗證集預測、測試集預測與機率（`*_test_probs.pt`，含 out-of-fold 機率）。模型權重沒有保留。
- **分析**：腳本 58 → `research/output/batch3_runs.{md,json}`。
- **主要結果**（最終稿表 2–8、10）：
  - 三模型 15 checkpoint 集成：overall Macro-F1 0.6526 ± 0.0033（seed 42、13、77）。
  - 架構比較（五個 seed）：Dm − C +0.0002 [−0.0072, +0.0075]，沒有穩定差異。
  - RoBERTa seed 42 同一個指令跑三次：0.6515、0.6446、0.6528，變動和換 seed 相當。
  - 同樣 15 個成員：RoBERTa 三個 seed 0.6570，三模型集成低 0.0044。
  - 調門檻：13 個單一 backbone 系統中 12 個在測試集變差。

## 重現分析

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --no-project --with numpy --with torch \
    python research/scripts/58_batch3_runs.py
```

腳本 56 另外需要競賽時期 TITAN RTX 上的原始 5-fold 目錄（放在 repo 外的
`../experiments/`），沒有收進 repo。
