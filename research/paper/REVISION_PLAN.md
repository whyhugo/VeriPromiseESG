# 修稿計畫（camera-ready）

依據：投稿版 `submitted/NTCIR-19_paper_80.pdf`（原始檔 `src/main.tex`）、三位委員的意見
`reviews/reviews.md`、投稿前內部審閱 `reviews/internal/codex_review_2026-08-31.md`，
以及 `research/scripts/`、`research/output/` 中既有的實驗。

初版 2026-10-25；2026-10-29 重新評估，加入 §1.3 的訓練預算證據與 §3 的先導實驗；
2026-10-30 依截止日重排，見 **§8（以 §8 為準）**。

外部條件（2026-10-30 確認）：camera-ready **11 月 1 日**截止，頁數上限 **8 頁**（投稿版
6 頁），標題大概可以改。

---

## 0. 結論

1. 三位委員的意見方向一致：**主軸從「ensemble 系統」改為「factorization 與階層錯誤
   傳遞」**，ensemble 降為強基線。B、C 要求的實驗（一致設定、多 seed、backbone 互補）
   都是為了讓這個主軸站得住。
2. 但新主軸所依據的 Table 5，現有證據**指向它可能是訓練設定造成的假象**（§1.3）：
   joint 模型只訓練 4 個 epoch，而且 VT 的 loss 被乘上 0.15。在 15 epoch、不加權的
   設定下，共享 encoder 的 VT（0.6475）反而略高於 factorized（0.6392）。
3. 所以第一步不是跑完整的格子實驗，而是**一個約 2 GPU 小時的先導實驗**（§3 P1），
   先確認 Table 5 的差距在投稿設定下是否還存在。論文主軸怎麼寫，取決於這個結果（§4）。
4. 不需要 GPU 的修改可以先做：釐清指標定義、oracle 改用投稿系統重算、Table 5 術語
   修正、threshold 段落改為保守表述。這些只缺測試集 gold 標籤（需 clone 資料集）。

---

## 1. 投稿版本身的問題（委員沒有指出，但修稿必須處理）

### 1.1 Table 5 的「joint label」不是 joint-label 分類器

論文寫「the joint-label model predicts a permitted combination」，讀起來像是對合法標籤組合
做單一分類。實際來源是 `research/scripts/14_joint_multitask_control.py` 的 "projected onto
feasible set" 列：共享 encoder 加四個 head 的多任務模型，推論時才把四個 head 的機率投影到
合法組合上。

### 1.2 Table 5 的「factorized」同時改變了三件事

來源是 `research/scripts/13_dedicated_heads_full.py`：

- 四個**各自獨立的 RoBERTa-large**（參數量是對照組的 4 倍）；
- 每個模型只用上游 gold 為 Yes 的列訓練（條件式訓練），標籤集合不含 N/A；
- `evidence_quality` 改成 Clear／Not Clear 二分類，`Misleading` 永遠不會被預測。

用 `research/scripts/15_dedicated_ensemble_free.py` 可以部分拆開（四項等權平均，由報告數字
換算，RoBERTa，1 seed，4 epochs）：

| 系統 | overall Macro-F1 | VT |
|---|---:|---:|
| 共享 encoder，投影（Table 5 的 joint） | 0.6066 | 0.5273 |
| 獨立 encoder，完整標籤集，投影 | 0.6279 | 0.6020 |
| 獨立 encoder，條件式訓練，cascade（Table 5 的 factorized） | 0.6335 | 0.6225 |

0.0269 的差距中，約 0.021 來自「每個任務各自一個 encoder」，約 0.006 來自條件式訓練。

### 1.3 Table 5 用的訓練設定跟投稿系統不同，而且差異正好偏向 VT

| | 投稿系統（Method 一節，`scripts/train_baseline.py`） | 腳本 13、14、15 |
|---|---|---|
| epochs | 15，依 selection criterion 挑最佳 epoch | 4，不挑 checkpoint |
| learning rate | 4e-5（RoBERTa），linear warmup | 1e-5，OneCycle |
| 任務 loss 權重 | 不加權（論文明寫） | 腳本 14 **用 0.20/0.30/0.35/0.15 加權**（第 49、130 行），VT 權重最低 |
| fold seed | 42 | 20260824 |
| 精度 | FP16 | BF16 |

`research/output/training_budget_curve.md`（腳本 20）顯示，VT 是四個任務中**最晚收斂**的：
第 4 epoch 的 validation Macro-F1 是 0.588，第 14 epoch 是 0.626（+0.038）。
`evidence_quality` 在第 3 epoch 就已飽和。

把現有的 VT 數字放在一起：

| 設定 | 共享 encoder 的 VT | 獨立 encoder 的 VT |
|---|---:|---:|
| 4 epochs、lr 1e-5（腳本 13–15） | 0.5273（投影）／0.5291（自由），且 VT loss × 0.15 | 0.6020（完整標籤）／0.6225（條件式） |
| 15 epochs | **0.6475**（投稿設定的 RoBERTa 5-fold，Table 3） | **0.6392**（腳本 20，lr 1e-5） |

對應的 overall Macro-F1：4 epochs 時共享 0.6066、獨立 0.6335；15 epochs 時共享 **0.6517**、
獨立 **0.6419**。

15 epoch 這兩列的 lr 和 seed 都不同，不是嚴格的對照。但方向很清楚：**Table 5 的 VT 差距
很可能來自 joint 模型訓練不足，加上 VT loss 被降權，而不是 factorization 本身**。這是修稿
最大的風險，必須先用 §3 的先導實驗確認。

### 1.4 Oracle 分析用的系統跟投稿系統不同

§6.4 的 0.4642 → 0.5796，以及「232 列、recall 0.514」，來自
`research/scripts/17_headroom_decomposition.py`，用的是 `ens_3way_tuned.csv`。但內文寫的是
「The submitted system predicts…」，而投稿系統是 `ens_3way_raw.csv`。Table 6 的混淆矩陣用的
則是 raw。

oracle 的實作也不只是「換成 gold gate」：gold 說有證據、模型卻預測 N/A 的列，會被補成
`Clear`（腳本 17 第 70–72 行）。論文寫的「leaving the quality predictions unchanged」不精確。

### 1.5 指標定義有一處混用（直接關係到委員 B）

- §6.6 的「tuning increases the out-of-fold aggregate by 0.0091」是**競賽加權分數**
  （`scripts/tune_thresholds.py` 第 149–150 行用 0.20/0.30/0.35/0.15 彙總），但同一節
  Table 7 和正文其他地方報的都是**等權**的 overall Macro-F1。
- §4.1 用加權分數挑 checkpoint，§6.2 的 fold 標準差（0.0165 等）也是加權分數的標準差。
- Overall Micro-F1、weighted F1 的彙總方式（四項等權平均）只在 §6.1 一句帶過。

### 1.6 其他

- Table 7 的 bootstrap 區間在 repo 裡找不到產生腳本。
- 本機沒有測試集 gold 標籤（`data/veripromiseesgdataset/` 不存在），也沒有競賽期的
  `experiments/` 目錄（各 fold 的 checkpoint、OOF 與 test 機率）。
- `scripts/train_baseline.py` 的 `--seed` **同時決定 fold 切分和模型初始化**（第 263–267、
  713 行）。多 seed 實驗若要固定 fold、只換初始化，需要多一個 `--split-seed` 參數。

---

## 2. 委員意見 → 修改項目

| # | 委員 | 意見 | 要做的事 | 需要 GPU？ |
|---|---|---|---|---|
| R1 | A | story 轉向 factorization 與階層錯誤傳遞 | 改寫摘要、緒論、貢獻、結論；Table 5 與錯誤傳遞分析升為主結果。**寫法取決於 P1 結果**（§4） | 要：P1、P2 |
| R2 | A | threshold tuning 保守解讀 | §6.6 縮短，改為附帶分析；有多 seed 結果時補上方向是否穩定 | 選做：P3 順便產出 |
| R3 | B | 釐清 overall Macro-F1 與競賽加權分數 | 新增一小段 Evaluation：overall = 四項等權平均（同 dataset paper Table IV）；加權分數**只**用於挑 checkpoint；§6.6 的 0.0091 改報等權版本或明說是加權（§1.5） | 不需要 |
| R4 | B | 以一致設定檢驗集成增益 | Ensemble 比較改為**同模型數**：3 backbones × 1 seed 對 1 backbone × 3 seeds（都是 15 個模型），同 fold、raw argmax | 要：P3 |
| R5 | B | oracle gate 明確標為診斷上限 | 表格與內文改為「diagnostic upper bound」；改用 raw 系統重算；說明補 Clear 的規則，兩種版本都報 | 不需要（要 gold） |
| R6 | C | 多 seed 重複 | 主要比較報 3 seeds 的平均 ± 標準差，加跨 seed 的配對檢定 | 要：P2、P3 |
| R7 | C | backbone 互補分析 | 新增一小節：答錯與否的相關、不一致率、oracle-any、leave-one-out，並以同 backbone 跨 seed 的數字為基準 | 要：P3 的預測 |

---

## 3. 實驗（依優先順序）

所有訓練實驗都用**投稿系統的設定**：15 epochs、各 backbone 原本的 lr 與 batch size、
class-weighted loss 且任務之間**不加權**、依 selection criterion 挑 epoch、fold seed 42。

### P0 不需要 GPU（clone gold 之後立刻可做）

- 用 `ens_3way_raw.csv` 重算 §6.4 的 oracle 與 232 列、recall 0.514（R5）。
- 逐層 oracle：PS 換成 gold 之後 ES、VT、EQ 各提升多少；ES 換成 gold 之後 EQ 提升多少。
  Gate 報兩種版本：只換 gate，以及換 gate 並把 N/A 補成 Clear（R1、R5）。
- 寫 Table 7 的 paired bootstrap 腳本，之後所有區間都由它產生。
- 用等權彙總重算 §6.6 的 OOF 增益（需要 OOF 機率；若 `experiments/` 找不回來，改在 P3
  的新 run 上算）。

### P1 先導：Table 5 在投稿設定下還成立嗎？（最優先，約 2 GPU 小時）

RoBERTa，fold seed 42，1 個 seed：

- **J15**：共享 encoder 四 head，投稿設定（不加權 loss、15 epochs）。若找得回競賽期的
  RoBERTa checkpoint，可直接沿用，不必重訓。
- **D15**：腳本 13 的 cascade，改成 15 epochs、投稿設定的 lr 與 checkpoint 選擇。

判讀：D15 − J15 的 overall Macro-F1 與 VT 差距。如果差距縮到 0.01 以內或反轉，就照 §4
的情境 B 走；否則照情境 A 走。

### P2 Formulation 格子（R1、R6）

RoBERTa，每格 × 3 seeds：

| 格子 | encoder | 訓練資料／標籤 | 解碼 |
|---|---|---|---|
| F0 | 共享，4 heads | 全部列、完整標籤 | 各自 argmax（= 投稿系統的單一 backbone） |
| F1 | 同 F0 | 同 F0 | 投影到合法組合（共用 F0 的權重，不需另外訓練） |
| F2 | 共享，單一 head | joint label（合法組合共 17 個；train+val 只出現 15 個，其中 3 個各只有 1 列） | argmax（真正的 joint-label） |
| F3 | 每個任務一個 | 全部列、完整標籤 | 投影 |
| F4 | 每個任務一個 | 條件式訓練 | cascade（= Table 5 的 factorized） |
| F0w | 同 F0，但任務 loss 用 0.20/0.30/0.35/0.15 加權 | | 只跑 1 seed，用來量 loss 加權的影響 |

可以拆出的效應：強制階層（F0 → F1）、真 joint-label 對 factorized（F2 對 F3/F4）、獨立
encoder（F1 → F3）、條件式訓練（F3 → F4）、loss 加權（F0w 對 F0）。F2 若時間不夠可以
不做，但論文就必須停用「joint-label」這個詞。

### P3 投稿系統多 seed、ensemble 增益與 backbone 互補（R4、R6、R7、R2）

- 三個 backbone × 5 folds × 3 seeds，fold 固定為 seed 42，只換初始化（需要先加
  `--split-seed`）。seed 42 那一份若能從競賽機器找回 `experiments/`，就只需再跑 2 個 seed。
- 從預測計算（不需再訓練）：
  - 1、2、3 個 backbone 的所有組合，每個 seed 一份，報平均 ± 標準差。
  - **同模型數對照**：3 backbones × 1 seed 對上 1 backbone × 3 seeds。
  - 每個任務、每對 backbone：答錯與否的相關（phi 或 Cohen's κ）、不一致率、oracle-any
    上限；以同一 backbone 跨 seed 的相同數字作為基準。
  - Leave-one-backbone-out。
  - 每個 seed 各跑一次 threshold tuning，看調整方向是否穩定。

### 算力估計

以 `reports/competition_report.md` 第 177–179 行的 TITAN RTX 實測時間為準：RoBERTa 5-fold 約
106 分鐘，MacBERT 約 105 分鐘，DeBERTa 約 434 分鐘。

| 項目 | 估計 |
|---|---|
| P1 | 約 2 小時（J15 可沿用則約 1 小時以上，視 D15 的條件式子集大小而定） |
| P2 | F0 約 1.8 h × 3、F3／F4 各約 4 × 1.8 h × 3、F2 約 1.8 h × 3、F0w 約 1.8 h，合計約 50 小時 |
| P3 | 兩個新 seed × (1.8 + 1.8 + 7.2) h ≈ 22 小時；seed 42 也要重訓則約 33 小時 |

全部約 70–85 GPU 小時（TITAN RTX）。RunPod 上的較新 GPU 可大幅縮短，設定沿用
`research/runpod/`。

---

## 4. 論文主軸：依 P1 結果分兩種情境

**情境 A：factorized 在投稿設定下仍明顯勝出。**
照委員 A 的建議改寫：factorization 是主結果，P2 的格子拆出它的來源（獨立 encoder 或條件式
訓練），P0 的逐層 oracle 說明錯誤如何沿階層傳遞，ensemble 降為強基線。

**情境 B：差距消失或反轉（依 §1.3，這個可能性較高）。**
Table 5 的結論必須撤回並明白寫出原因：投稿版的比較沒有控制訓練預算與任務 loss 權重。
主軸仍然放在委員 A 要的 factorization 與錯誤傳遞，但內容變成：

1. 在一致的設定下，factorization 相對共享 encoder 沒有可靠的增益；先前觀察到的 VT 差距
   來自訓練預算與 loss 權重（P2 的 F0w 與 P1 直接量化這一點）。
2. 錯誤傳遞（P0 的逐層 oracle）是站得住的發現，成為主結果。
3. 強制階層一致性的代價（F0 → F1）。

情境 B 需要在回覆信中坦白說明。撤回投稿版的主要對照是重大修改，**寫之前要先和共同作者、
必要時和主辦方確認**。

---

## 5. 論文修改（依章節）

| 章節 | 修改 | 依賴 |
|---|---|---|
| 標題 | 若主辦方允許，副標題改為 factorization／error propagation；否則維持 | 主辦方 |
| 摘要、緒論、貢獻、結論 | 依 §4 的情境改寫 | P1、P2 |
| 新增 Evaluation 小節 | 定義三種 overall 的彙總方式；selection criterion 只用來挑 checkpoint（R3） | 無 |
| §6.1 | 數字不變；ensemble 增益改用 P3 的同模型數對照 | P3 |
| §6.2 | 加權分數的 fold 標準差要標明是加權分數，或改報等權 | P0 |
| §6.3 Table 5 | 換成 P2 的格子，報平均 ± 標準差；術語修正（§1.1、§1.2） | P2 |
| §6.4 | 改用 raw；逐層 oracle；標為 diagnostic upper bound；寫明補 Clear 的規則（R5） | P0 |
| 新增小節 | Backbone complementarity（R7） | P3 |
| §6.6 | 縮短、保守表述；0.0091 改為等權或標明加權（R2、R3） | P0、P3 |
| §7 Limitations | 刪掉已解決的（one seed 等），新增尚未解決的 | 全部 |
| 回覆信 | 逐點對應 R1–R7 | 全部 |

---

## 6. 執行順序

已由 §8 取代。

## 7. 待確認

- [x] camera-ready 11/1 截止、上限 8 頁、標題大概可改
- [x] 競賽期的 `experiments/` 已下載到 `/Users/whyhugo/Developer/ai-cup/experiments`，但見 §8.1：checkpoint 都不完整
- [ ] 測試集 gold 標籤：本地沒有（§8.1），需要 clone 官方資料集 repo
- [x] 算力：之後一律用 RunPod，設定方式見 `research/runpod/SETUP_MAC.md`
- [x] 共同作者分工；情境 B 時的措辭：論文由作者主導，不另外確認

---

## 8. 11/1 截止下的實際範圍（2026-10-30）

§3 的完整格子（約 70–85 GPU 小時）在兩天內做不完。這一節是實際要做的範圍，以這一節為準。

### 8.1 現有資源的狀況

- **`experiments/` 的 checkpoint 全部不完整。** 每個 `best_model.pt` 都只有約 70 MB
  （RoBERTa-large 應超過 1 GB），zip 結構損壞，無法載入，應該是下載中斷。
  可用的是每個 fold 的 `predictions_val.json`（OOF **標籤**，沒有機率）、`cv_summary.json`、
  `history.json`。要重新取得 checkpoint，得從訓練機器
  `/datas/store163/whyhugo/aicup/VeriPromiseESG/experiments/` 重新下載（約 20 GB）。
  下面的計畫**不依賴這些 checkpoint**。
- **本地沒有測試集 gold。** `data/vpesg4k_test_2000.{csv,json}` 只有 `id`、`data`、
  `company` 等欄位，沒有四個標籤欄位。gold 是賽後才在
  `github.com/veripromiseesg/veripromiseesgdataset` 釋出的（腳本 05 的說明），論文所有
  test 數字都靠它。P0 和所有 test 評分都需要它。
- **OOF 預測已足夠做 backbone 互補分析（R7）。** 用三個 backbone 的 2,000 列 OOF 標籤
  先算了一次：

  | 任務 | 單一 backbone Macro-F1（rob／mac／deb） | 兩兩答錯相關 phi | 兩兩不一致率 | RoBERTa 準確率 → 任一答對 |
  |---|---|---|---|---|
  | PS | 0.810／0.800／0.784 | 0.54–0.66 | 7–10% | 0.896 → 0.943 |
  | ES | 0.698／0.684／0.680 | 0.50–0.56 | 16–19% | 0.781 → 0.888 |
  | EQ | 0.463／0.446／0.443 | 0.50–0.52 | 24–26% | 0.715 → 0.850 |
  | VT | 0.604／0.599／0.539 | 0.44–0.49 | 29–33% | 0.629 → 0.803 |

  錯誤相關遠小於 1，越下游的任務不一致越多，但三者投票的 Macro-F1 只比 RoBERTa 多
  0.006–0.017。還缺「同一 backbone 不同 seed」的基準，才能判斷這是 backbone 的
  異質性，還是任何兩個模型都會有的差異；這個基準由 §8.2 的多 seed run 提供。

### 8.2 合併後的訓練（一套流程，3 個 seed，3 個 pod 平行）

fold 切分固定用 seed 42，只換初始化 seed：42、13、77。全部用 RoBERTa，在同一種 GPU 上跑。

| run | 用途 | 流程 | 每個 seed |
|---|---|---|---|
| J：共享 encoder，15 epochs，loss 不加權 | Table 5 的 joint 側（R1、R6）；F0 → F1 的投影代價 | 腳本 14，加 `--seed`、`--loss-weights none`、儲存機率 | ✓ |
| D：factorized cascade，15 epochs | Table 5 的 factorized 側（R1、R6） | 腳本 13，加 `--seed`、儲存機率 | ✓ |
| Jw：同 J，但 loss 用 0.20/0.30/0.35/0.15 加權 | 直接量化 loss 加權的影響 | 腳本 14 | 只跑 seed 42 |
| C：投稿設定的 5-fold CV | 1 backbone × 3 seeds（R4 的同模型數對照）；同 backbone 跨 seed 的互補基準（R7）；單一 fold 對 5-fold 平均（ablation） | `scripts/train_baseline.py`，加 `--split-seed`、讓 `predict_test.py` 儲存各 checkpoint 的機率 | ✓ |
| A1：只用官方 train 1,000 列，用官方 val 挑 epoch | ablation：合併 train+val 的貢獻 | `train_baseline.py` | ✓ |
| A3：合併 2,000 列全部訓練，固定 epoch 數 | ablation：不切 fold、單一模型 | `train_baseline.py --full-train`，epoch 數取 C 各 fold 最佳 epoch 的中位數 | ✓ |

J 和 D 用同一支程式的同一套訓練設定（OneCycle、15 epochs、取最後一個 epoch），彼此是
嚴格對照，只差 formulation。它們跟投稿系統的設定（linear warmup、挑最佳 epoch）不同，
這點在論文中說明；C 用的才是投稿設定。

ablation（回應委員 C 的「各模組的獨立貢獻」）用的四個點：

| 設定 | 訓練資料 | 推論 |
|---|---|---|
| A1 | 官方 train 1,000 列 | 單一模型 |
| C 的單一 fold | 合併後的 80%（1,600 列） | 單一模型 |
| A3 | 合併 2,000 列 | 單一模型 |
| C | 合併後 5 個 fold | 5 個模型平均 |

這樣可以把「資料量」和「fold 平均」分開。限制：A1 用 1,000 列 val 挑 epoch，A3 不挑
epoch，選模方式不完全一樣，論文要寫明。

時間粗估（RTX 4090 約為 TITAN RTX 兩倍快）：C 約 55 分鐘、J 約 55 分鐘、D 約 2.5–3 小時、
A1 與 A3 各約 15 分鐘，每個 pod 約 4.5–5 小時；Jw 加在 seed 42 那個 pod，再多約 1 小時。

**不做**：MacBERT 與 DeBERTa 的多 seed（DeBERTa 一輪約 7 小時）、真正的 joint-label
分類器 F2（論文改稱「shared-encoder」，不再用 joint-label 這個詞）、腳本 15 的獨立 encoder
完整標籤版 F3。這些寫進 Limitations。

### 8.3 時程

| 時間 | 你 | Claude |
|---|---|---|
| 10/30 | 加 SSH 公鑰、建 network volume、開 3 個 pod，把 IP 和 port 給 Claude；決定是否 clone gold | 改腳本 13、14、`train_baseline.py`、`predict_test.py`；本機用 `--limit-data` 做冒煙測試；P0（需要 gold）；先改不依賴實驗的段落（R3、R5、R2、Table 5 術語） |
| 10/30 晚 – 10/31 | 確認 pod 在跑 | 在 3 個 pod 上啟動與監看訓練，結果拉回本機 |
| 10/31 | 依 P1（J 對 D）的結果，跟共同作者決定 §4 的情境 | 產生所有新表格與 bootstrap 區間；依情境改寫摘要、緒論、§6、結論 |
| 11/1 | 最後校稿、在 Overleaf 編譯、提交 | 回覆信草稿、數字出處核對 |

風險：D 要跑 4 個 encoder，是最慢的一項。如果 10/31 中午前 3 個 seed 還沒跑完，就用
已完成的 seed 寫，並在論文標明實際的 seed 數。

### 8.4 進度（2026-10-30）

- **Gold 已取得。** 官方資料集已 clone 到 `data/veripromiseesgdataset/`。train、val 與 test
  的文字跟本地 `data/` 完全一致，唯一的差別是 test 多了四個標籤欄位。
- **P0 完成**（腳本 55，`research/output/camera_ready_checks.md`）：
  - Table 3、Table 6 逐位一致。
  - Table 7 點估計相同，區間差距在 0.0004 內，可以改引腳本 55。
  - §6.4 要改用**投稿系統（raw）**的數字：EQ 0.4617 → 0.5711（+0.1094）；gate
    誤判 247 列（121 列沒有承諾、126 列有承諾但沒有證據）；ES=No 的 recall 0.534。
    這是 Clear 補值規則下的結果（gold ES=Yes 但預測 EQ=N/A 的 103 列補 Clear），
    論文要寫明這條規則；若不補值，增益是 +0.0895。
- **Table 5 措辭。** 腳本 13 是對每個任務的條件子集各自做分層切分，跟腳本 14 的
  fold 並不相同。論文不能寫「same folds」，要改成「same fold seed」或「same
  protocol」。
- **腳本已改好，還沒在 GPU 上測過**（本機沒有 torch）：
  - 腳本 13、14：加 `--seed`、`--split-seed`、`--tag`、`--out-dir`、`--limit`，
    儲存 OOF 與 test 機率，並可從最後完成的 fold 接續。
  - 腳本 14：另加 `--loss-weights`。
  - `train_baseline.py`：加 `--split-seed`、`--holdout-val`。
  - `predict_test.py`：加 `--save-probs`。
  - 每個 pod 跑 `research/runpod/run_seed.sh`，先用 `--smoke` 跑一次。
- **A3 的限制。** `--full-train` 的 linear warmup 會依 A3 自己的 epoch 數排程，跟 C 的
  15 epoch 排程不同，論文要寫明。
- **不依賴實驗的段落已改好**（`src/main.tex`，尚未在 Overleaf 編譯）：
  - R3：新增 §Evaluation Metrics，定義各項指標；明寫競賽加權只用於挑 epoch，不當結果報告。
  - R5：§6.4 改用 raw 系統的數字，寫明 Clear 補值規則和不補值時的 +0.0895，並標為診斷上限。摘要和結論同步修改。
  - R2：§6.6 改名為 Post-hoc Threshold Tuning。OOF 增益改報不加權的數字，並註明是 in-sample；Table 7 改用腳本 55 的區間；明寫 tuned 那一列沒有提交。
  - Table 5：「joint label」改稱「shared encoder, projected」，寫清楚投影規則、兩邊的三個差異，以及 shared-encoder 那次是用加權 loss 訓練的。Table 5 的數字等 §8.2 跑完再換，tex 裡有 `% REVISION` 註記。
- **§8.2 的 run 全部完成**（2026-10-30，三台 RTX 4090 各約 2–2.7 小時），結果在
  `experiments/rev_s{42,13,77}/`，分析是腳本 56（`research/output/revision_runs.md`）：
  - P1 判讀：D − J（投影）三 seed 平均 +0.0094 [+0.0006, +0.0183]，各 seed +0.0006、
    +0.0144、+0.0134；VT +0.0264。差距低於 §4 設的 0.01 門檻，形式上屬情境 B，但區間
    不含 0。論文寫成「factorized 有小幅、依 seed 而異的優勢，舊版的 0.0269 來自較短的
    預跑」，沒有改標題，也沒有把 factorization 升為主軸。作者是唯一決定者，不需要另外確認（2026-10-30）。
  - Jw − J（seed 42）−0.0014，loss 加權不是主因。
  - C 重跑：test 0.6514 ± 0.0012，原始 0.6517；seed 42 重跑 +0.0012。
  - R4：15 成員時三 backbone − RoBERTa 三 seed = +0.0010 [−0.0089, +0.0112]。
  - Ablation：A1 0.6082 → 單 fold 0.6273 → A3 0.6378 → C 0.6514。
  - R7：backbone 之間的錯誤相關較低、不一致較多，但投票增益反而小於同 backbone 三 seed。
  - 論文已更新：摘要、貢獻、§5 硬體段落、§6.1、§6.2、Table 5 與文字、新 §6.4（兩張表）、
    Limitations、結論。尚未在 Overleaf 編譯，頁數需要確認（上限 8 頁）。
- **逐層 oracle 補上**（P0 原本列了但先前漏做；腳本 55 的「Error propagation」小節）。
  新小節 Error Propagation Along the Label Hierarchy 與 Table（propagation）：
  - 下游任務的錯誤拆成 gate 錯誤（該 N/A 卻給了實質標籤，或反過來）與內容錯誤。
    gate 錯誤占 ES 錯誤的 52%、EQ 的 66%、VT 的 30%。
  - 用 gold 上游當 gate（不補值）：PS → ES +0.102、PS → VT +0.071、PS → EQ +0.043、
    ES → EQ +0.090。
  - 摘要、緒論、貢獻與結論同步改寫。
- **頁數**：作者在 Overleaf 確認約 7.5 頁（加逐層 oracle 之前），Table 5 維持原本字級。
- **不做**：R2 的「每個 seed 各做一次 threshold tuning」（選做）。C 的三個 seed 有 test
  機率，但 threshold tuning 要 OOF 機率，而 train_baseline 只存 OOF 標籤。Limitations
  已寫明 tuning 的結論只基於兩個系統。

---

## 9. 第二批實驗（2026-10-31，不受截止日限制）

目的：把 D − J 的 +0.0094 拆開、讓它在更多 seed 下站得住，並回答「拆解式能不能改善提交系統」。

| run | 內容 | seed | 腳本 |
|---|---|---|---|
| F3 | 每個任務一個 encoder，全部 2,000 列、含 N/A 的完整標籤集，投影解碼；fold 與 J 相同 | 42、13、77、101、202 | 13 `--formulation full` |
| J、D | 補兩個 seed，湊滿 5 個 | 101、202 | 14、13 |
| Dsub | D 改用投稿配方（pooled head、linear warmup、grad clip、fp16／DeBERTa fp32、每個任務每個 fold 挑驗證 Macro-F1 最好的 epoch） | RoBERTa 42、13、77；MacBERT、DeBERTa 42 | 13 `--recipe submitted` |

可以回答的比較：
- J → F3（獨立 encoder 的效果，兩邊都投影）、F3 → D（條件式訓練加 cascade 的效果），各 5 個 seed。
- D − J 的 5 seed 平均與區間。
- Dsub RoBERTa 對 C，同配方、同 seed 一對一（3 個 seed）。
- 三 backbone Dsub（各任務機率跨 backbone 平均後再 cascade）對提交系統 0.6600。

限制：Dsub 每個任務各自挑 epoch，C 是四個任務一起用 selection criterion 挑；cascade 的 fold 是各任務的條件子集各自分層，跟 C 不同。

分配：5 台 RTX 4090，`research/runpod/run_batch2.sh <1-5>`，估計總共約 20 GPU 小時、5–6 小時跑完（DeBERTa 那台最久）。

### 9.1 結果（2026-10-31，腳本 57，`research/output/batch2_runs.md`）

五台都成功，自動上傳 HF、驗證、terminate。

- 統一設定、五個 seed：D − J proj = +0.0099 [+0.0019, +0.0183]，五個 seed 全為正
  （+0.0006 到 +0.0144），主要在 VT（+0.031）。拆解：F3 − J proj = +0.0101，
  D − F3 proj = −0.0002。**優勢全部來自每個任務一個 encoder，條件式訓練與 cascade 沒有貢獻。**
- 投稿配方：Dsub − C = −0.0013 [−0.0094, +0.0067]（各 seed −0.0015、+0.0040、−0.0065）。
  配方讓 shared encoder 提升 +0.0101，對 cascade 沒有影響（−0.0007）。Dsub 的 VT +0.020、
  EQ −0.021；exact match 0.5265 對 0.4985，SCR 100% 對 95.2%。
- 三 backbone Dsub（seed 42）0.6555，提交系統 0.6600（−0.0045 [−0.0161, +0.0073]）。
- 論文已更新：Table 5 改為兩段（統一設定五 seed；投稿配方三 seed），新增 separate-encoder
  列與 exact 欄；摘要、貢獻、Limitations 第五點與結論改寫。另修正「提交系統 SCR 94.2%」
  為 96.0%（94.2% 是 tuned 版本）。

### 9.2 數字核對與 review 後的修改（2026-10-31）

- 數字核對修正三處：截斷比例原本是「字元數 > 384」，改為實際 token 數；Table 4 MacBERT PS 0.799；
  GPU 容量不寫（第二批有一台 48 GB）。
- 依 review agent 的意見全部修改：標題與緒論改以標籤階層為主軸；Results 重排為測試、CV、
  formulation、上下層錯誤（合併 EQ／VT 分析並加上 cascade oracle 與錯誤重疊）、ensemble／ablation、
  調門檻；「錯誤傳遞」只用在 cascade；oracle 改稱 diagnostic estimate，摘要統一用不補值版本；
  投稿配方段加入投影後的 C；交代 4 倍參數、60 對 15 個 encoder、跨 GPU；Table 2 改為一句話；
  CV 表與互補性表改單欄；Table 3 不再加粗 tuned 列並補上競賽加權分數 0.6362；Table 10 區間改由
  腳本 57 產生；Limitations 與結論改寫。
- 沒採用的一點：review 建議用 F3 與 D 的 PS 差距（0.0010）當作雜訊下限，但兩者的 fold 切法不同
  （F3 用 J 的 fold、D 依各任務標籤分層），不是相同設定，所以不寫。

## 10. 第三批：架構比較全部改用 main recipe、五個 seed（2026-11-01）

起因：Table 5 上半（common schedule，五 seed）與下半（main recipe，三 seed）用不同訓練設定，
而且 separate-encoder 只在 common schedule 下跑過。三種模型的 fold 也不同：C 依 evidence_status
分層，F3 依 evidence_quality 分層，D 依各任務自己的標籤分層。

做法：腳本 13 新增 `--fold-stratify evidence_status`，F3 與 D 都用 train_baseline.py 的 fold
（cascade 的每一列留在它在 train_baseline 中的那一折），已驗證三者 held-out 的列完全相同。
`research/runpod/run_batch3.sh <1-6>`：

| 代號 | 內容 | seed |
|---|---|---|
| C | shared encoder，main recipe（train_baseline.py） | RoBERTa 101、202（42、13、77 已有）；MacBERT、DeBERTa 42、13、77 |
| Fm | 每個任務一個 encoder、完整標籤，main recipe | RoBERTa 42、13、77、101、202 |
| Dm | factorized cascade，main recipe，新 fold | RoBERTa 五個 seed；MacBERT、DeBERTa 42 |

MacBERT、DeBERTa 的 C 在 RTX 4090 重跑，讓「三 backbone 對三 seed」、互補性、factorized
三 backbone ensemble 的比較都在同一種 GPU 上，也補上 backbone 的 seed 不確定性。
TITAN RTX 上的原系統（0.6600）保留為論文報告的系統，它的測試結果、錯誤分析、調門檻都描述
這個系統本身，不需要重跑。

完成後論文：Table 5 只留 main recipe 五 seed（shared／separate／factorized）；common schedule
縮成一段，只說明初版 0.0269 與 0.0099 的來源；cascade oracle 改用新 Dm。

### 10.1 實際執行（2026-11-01）

- 一台 6 × RTX 4090 的 pod，`run_batch3_all.sh` 每張 GPU 跑一份。六份同時向 HF 下載模型會被
  限流（429），所以先下載三個模型，訓練時 `HF_HUB_OFFLINE=1`。
- 主系統改用 4090 上三個 seed 的三 backbone 集成，0.6600 只留一句交代。為了在 4090 上重做
  調門檻，`predict_test.py` 另存每個 fold checkpoint 的 out-of-fold 機率；第一批的 RoBERTa C
  s42/13/77 沒有存，所以作為 part 7 重跑（`run_batch3_rerun.sh`）。
- `run_batch3_finish.sh` 接手收尾：暫停 `run_batch3_all.sh`（SIGSTOP，六份照跑），把 part 7
  的三個 seed 排到最先空出的 GPU，七份都結束後上傳 b3_p1…b3_p7 再刪除 pod；它若中途結束，
  就讓原本的收尾程式繼續，pod 不會一直開著。
- 收尾時又加了 part 8、9（因式分解串接 MacBERT seed 13、77，`run_batch3_extra.sh`）和
  part 10–12（共用編碼器 MacBERT seed 101、202，以及 RoBERTa seed 42 同指令重跑一次，
  `run_batch3_more.sh`），都用其他份跑完後閒置的 GPU。12 份全部成功，已上傳並刪除 pod。

### 10.2 結果與論文修改（2026-11-01，腳本 58，`research/output/batch3_runs.md`）

- 主系統（4090、三 backbone、15 個 checkpoint）：0.6526 ± 0.0033（seed 42、13、77）；
  TITAN 上的 0.6600 只留一句。比 RoBERTa 單一 seed 高 +0.0019 [−0.0047, +0.0089]。
- 同 seed、同指令、同一台機器跑兩次：測試差 −0.0069，OOF 標籤不一致率約為不同 seed 之間的
  75–80%。GPU 非決定性運算造成的差異和換 seed 差不多大。
- 架構比較（main recipe、五 seed、同 fold）：Dm − C 不投影 +0.0002 [−0.0072, +0.0075]；
  分開 encoder −0.0018，條件式訓練加 cascade +0.0042，都不顯著。common schedule 的 +0.0099
  不成立於 main recipe，論文改寫為一段說明。
- 同成員數：三 backbone（15）比 RoBERTa 三 seed（15）低 0.0044；RoBERTa 五 seed（25）0.6590 最高。
- 調門檻（用存下的 OOF 機率）：13 個單一 backbone 系統中 12 個變差（平均約 −0.009，區間不含 0），
  三 backbone +0.0024 不顯著，且 micro、exact match、一致率下降。
- 論文：摘要、貢獻、Setup（全部 4090）、Table 1、4（改為多 seed OOF）、5（只留 main recipe 五 seed）、
  6、7、8、10、錯誤分析（三 seed 平均）、Limitations、結論全部依腳本 58 更新。字數多約 180 字，
  需在 Overleaf 確認仍為 8 頁。
