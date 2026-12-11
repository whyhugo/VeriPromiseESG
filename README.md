# VeriPromiseESG — TEAM_10671

AI CUP 2026「ESG 永續承諾驗證競賽」本隊（TEAM_10671，國立臺灣師範大學）的系統與後續研究。

- **競賽**：Private Leaderboard 第 1 名（0.6538，官方加權分數；344 隊參賽）
- **論文**：〈TEAM_10671 at the NTCIR-19 AI CUP-VeriPromiseESG Track: Multi-Task Ensembles and Label-Hierarchy Error Analysis for Traditional Chinese ESG Promise Verification〉，收錄於 NTCIR-19 AI Cup 論文集（2026 年 12 月，東京）：[官方 PDF](https://research.nii.ac.jp/ntcir/workshop/OnlineProceedings19/pdf/ai_cup/08-AICUP-AICUP-WangH.pdf)；repo 內副本 [`research/paper/final/NTCIR-19_paper_80.pdf`](research/paper/final/NTCIR-19_paper_80.pdf)
- **作者**：Hugo Hsiu-Yu Wang、Chao-Hung Cheng、De-En Lin、Xin-Shao Hon

## 任務

輸入一段繁體中文永續報告書段落，預測四個有階層關係的標籤（資料集 VeriPromiseESG4K，訓練 1,000、驗證 1,000、測試 2,000 筆）：

| 子任務 | 標籤 |
|---|---|
| 承諾語句（promise_status） | Yes、No |
| 支持證據（evidence_status） | Yes、No、N/A |
| 證據清晰度（evidence_quality） | Clear、Not Clear、Misleading、N/A |
| 驗證時機（verification_timeline） | already、within_2_years、between_2_and_5_years、more_than_5_years、N/A |

競賽排名用官方加權分數：0.20 × 承諾 + 0.30 × 證據 + 0.35 × 清晰度 + 0.15 × 時機（皆為 Macro-F1）。論文改用四項 Macro-F1 的**不加權平均**（overall Macro-F1），兩者數字不同。

## 系統

共享編碼器加四個分類頭的多任務模型，用類別加權交叉熵訓練；把官方訓練與驗證集合併成 2,000 筆，做分層 5-fold 交叉驗證；三種中文預訓練模型（RoBERTa-wwm-ext-large、MacBERT-large、Erlangshen-DeBERTa-v2-320M）各 5 個 fold，共 15 個 checkpoint，機率平均後取最大值，不調門檻。

| 系統（官方測試集，overall Macro-F1） | 分數 |
|---|---|
| LLM + RAG 基準（資料集論文） | 0.5234 |
| 只用 RoBERTa 的 5-fold 集成 | 0.6507 |
| 三模型 15 checkpoint 集成（3 個 seed 平均） | **0.6526 ± 0.0033** |

論文另外分析了：拆開標籤階層的架構（輸出一定一致，但分數沒有穩定提升）、下層任務的錯誤有多少來自「該不該填 N/A」的判斷、同一個 seed 重跑的變異，以及調門檻為何在測試集上失效。

## 目錄

| 位置 | 內容 |
|---|---|
| `scripts/` | 競賽系統：訓練、推論、threshold tuning、產生報告圖 |
| `submissions/` | 競賽提交檔（最終提交為 `ens_3way_raw.csv`） |
| `reports/` | 競賽繳交的技術報告與圖 |
| `data/` | 官方資料集與欄位定義（`DATA.md`） |
| `notebooks/` | 主辦方提供的 baseline notebook |
| `research/paper/` | NTCIR-19 論文：最終稿、投稿版、LaTeX 原始檔、海報用圖 |
| `experiments/rev_s*`、`b2_p*`、`b3_p*` | 三批 RunPod 實驗的原始紀錄（不含模型權重），見 `research/paper/EXPERIMENT_LOG.md` |
| `research/` 其他 | 論文的實驗腳本、結果與 RunPod 批次腳本，見 [`research/README.md`](research/README.md) |

## 引用

```bibtex
@inproceedings{wang2026team10671,
  title     = {{TEAM\_10671} at the {NTCIR-19} {AI CUP-VeriPromiseESG} Track: Multi-Task Ensembles and Label-Hierarchy Error Analysis for Traditional Chinese {ESG} Promise Verification},
  author    = {Wang, Hugo Hsiu-Yu and Cheng, Chao-Hung and Lin, De-En and Hon, Xin-Shao},
  booktitle = {Proceedings of the 19th NTCIR Conference on Evaluation of Information Access Technologies (AI Cup)},
  address   = {Tokyo, Japan},
  month     = dec,
  year      = {2026},
  url       = {https://research.nii.ac.jp/ntcir/workshop/OnlineProceedings19/pdf/ai_cup/08-AICUP-AICUP-WangH.pdf}
}
```

## Baseline Script

本專案已將官方 notebook baseline 整理為可重跑的 Python script：

```bash
python3 scripts/train_baseline.py --tensorboard
```

預設會讀取 `data/vpesg_4k_train_1000.json`，並將每次實驗保存到 `experiments/<timestamp>_<experiment-name>/`，包含：

- `config.json`：模型、訓練參數、資料分佈
- `history.json` / `history.csv`：每個 epoch 的 loss 與各任務 F1
- `metrics.json`：最佳模型在 validation split 上的最終指標
- `predictions_val.json`：validation 預測與 ground truth 對照
- `best_model.pt`：最佳 validation weighted score 的 checkpoint
- `tensorboard/`：使用 `--tensorboard` 時的 TensorBoard logs

查看 TensorBoard：

```bash
tensorboard --logdir experiments
```

常用調整範例：

```bash
python3 scripts/train_baseline.py \
  --experiment-name bert_weighted_len384 \
  --max-len 384 \
  --class-weight balanced \
  --tensorboard
```

---

## Reproduction Guide

### 1. 環境配置

- 作業系統：Linux；Python 3.12
- 硬體：單張 NVIDIA TITAN RTX（24 GB VRAM）、16 核 CPU、62 GB RAM
- 安裝：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# 另需依 CUDA 版本安裝對應 PyTorch（本隊使用 torch 2.12.0 + CUDA 12.6）：
# pip install torch --index-url https://download.pytorch.org/whl/cu126
```

### 2. 資料放置

將官方三份資料放入 `data/`：`vpesg_4k_train_1000.json`、`vpesg4k_val_1000.json`、`vpesg4k_test_2000.json`。

### 3. 訓練三個骨幹（各 5-fold 交叉驗證、合併驗證集）

```bash
# (a) RoBERTa-large
python3 scripts/train_baseline.py --experiment-name roberta_large_mergeval_cv5 \
  --model-name hfl/chinese-roberta-wwm-ext-large \
  --merge-val --cv-folds 5 --cv-stratify-field evidence_status \
  --max-len 384 --batch-size 16 --lr 4e-5 --epochs 15 --class-weight balanced --fp16 --seed 42

# (b) MacBERT-large
python3 scripts/train_baseline.py --experiment-name macbert_large_mergeval_cv5 \
  --model-name hfl/chinese-macbert-large \
  --merge-val --cv-folds 5 --cv-stratify-field evidence_status \
  --max-len 384 --batch-size 16 --lr 4e-5 --epochs 15 --class-weight balanced --fp16 --seed 42

# (c) DeBERTa-v2-320M（不可用 fp16，batch 減半）
python3 scripts/train_baseline.py --experiment-name deberta_v2_320m_mergeval_cv5 \
  --model-name IDEA-CCNL/Erlangshen-DeBERTa-v2-320M-Chinese \
  --merge-val --cv-folds 5 --cv-stratify-field evidence_status \
  --max-len 384 --batch-size 8 --lr 2e-5 --epochs 15 --class-weight balanced --seed 42
```

每個骨幹會在 `experiments/<timestamp>_<name>/fold{1..5}/best_model.pt` 產生 5 個 checkpoint，共 15 個。

### 4. Ensemble 推論 → 產生最終提交檔

```bash
ROB=$(ls -d experiments/*roberta_large_mergeval_cv5 | head -1)
MAC=$(ls -d experiments/*macbert_large_mergeval_cv5 | head -1)
DEB=$(ls -d experiments/*deberta_v2_320m_mergeval_cv5 | head -1)

python3 scripts/predict_test.py \
  --checkpoint $ROB/fold{1,2,3,4,5}/best_model.pt \
               $MAC/fold{1,2,3,4,5}/best_model.pt \
               $DEB/fold{1,2,3,4,5}/best_model.pt \
  --output submissions/ens_3way_raw.csv
```

輸出 `submissions/ens_3way_raw.csv`（2,000 列 + 表頭，欄位 `id,promise_status,verification_timeline,evidence_status,evidence_quality`），即為上傳 AIdea 之最終檔案。**注意：最終提交採未調參的純 soft-voting，不要套用 `tune_thresholds.py` 的偏置（理由見報告 §關鍵決策）。**

### 5. 重要模組的輸入／輸出

| 程式 | 輸入 | 輸出 |
|---|---|---|
| `scripts/train_baseline.py` | 訓練 JSON（`--merge-val` 時併入 val） | `experiments/<run>/`：`config.json`、`cv_summary.json`、各 fold 的 `metrics.json`、`best_model.pt` |
| `scripts/predict_test.py` | 1+ 個 `best_model.pt`、測試 JSON、（選用）`--bias-file` | 提交用 CSV |
| `scripts/tune_thresholds.py` | 某 CV run 目錄（可多個骨幹） | `class_bias.json`（**最終未採用**，保留作為過擬合分析紀錄） |

### 6. 關鍵參數速查

| 參數 | 值 | 說明 |
|---|---|---|
| `--merge-val` | 開 | 併入官方驗證集 → 2,000 筆訓練 |
| `--cv-folds` | 5 | 分層 5-fold CV |
| `--cv-stratify-field` | evidence_status | 分層依據欄位 |
| `--max-len` | 384 | tokenizer 截斷長度 |
| `--class-weight` | balanced | 對抗類別不平衡 |
| `--seed` | 42 | 固定亂數（含 CV 切分），確保可重現 |

## 授權

程式碼以 MIT License 釋出（見 `LICENSE`）。`data/` 的競賽資料集版權屬原提供者，不在此授權範圍內。
