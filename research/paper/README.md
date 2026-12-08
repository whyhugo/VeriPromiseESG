# NTCIR-19 論文（paper 80）

〈TEAM\_10671 at the NTCIR-19 AI CUP-VeriPromiseESG Track: Multi-Task Ensembles
and Label-Hierarchy Error Analysis for Traditional Chinese ESG Promise
Verification〉，8 頁。

## 檔案

| 路徑 | 內容 |
|---|---|
| `final/NTCIR-19_paper_80.pdf` | **最終稿**（camera-ready，8 頁） |
| `src/main.tex`、`src/ntcirsample.bib`、`src/figures/drawio_architecture.pdf` | 最終稿的 LaTeX 原始檔（Overleaf），內容與最終稿一致 |
| `submitted/NTCIR-19_paper_80.pdf` | 當初投稿的 6 頁版本，凍結不改 |
| `submitted/TEAM_10671_ESG永續承諾驗證競賽_技術文件.pdf` | 競賽繳交的技術文件（中文，15 頁） |
| `template/NTCIR-19_template.tex` | 主辦方的 NTCIR-19 範本 |
| `poster/poster_panel_{a,b,c}.{pdf,png}` | 海報第 5 區的三張小圖，由 `research/scripts/59_poster_panels.py` 產生 |
| `EXPERIMENT_LOG.md` | 競賽後三批 RunPod 實驗的內容、指令、原始紀錄位置與主要結果 |

## 最終稿數字的出處

除表 9 外，最終稿的結果都來自 RTX 4090 上的第三批實驗，由
`research/scripts/58_batch3_runs.py` 產生 `research/output/batch3_runs.{md,json}`。
輸入是 `experiments/b3_p*/` 的原始紀錄，已收進 repo。各批實驗的內容見
[`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)。

| 論文位置 | 出處 |
|---|---|
| 表 2 測試集結果、§6.1 | `batch3_runs.md` §1 |
| 表 3 單一 backbone、§6.2 同 seed 重跑 | §2 |
| 表 4 共享編碼器、分開編碼器、拆開階層（五個 seed）、§6.3 | §3、§4 |
| 表 5 閘門與內容錯誤、表 6 EQ 混淆矩陣、§6.4 | §5 |
| 表 7 同成員數的集成 | §6 |
| 表 8 互補性 | §7 |
| 表 10、§6.6 threshold tuning | §8 |
| 表 9 訓練資料與 fold 平均的消融 | 較早一批實驗：`research/scripts/56_revision_runs.py` 的 §4，`research/output/revision_runs.md` |

重跑分析（本機只需 CPU）：

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --no-project --with numpy --with torch \
    python research/scripts/58_batch3_runs.py
```

測試集 gold 標籤來自外部資料集 repo，需先 clone 到 `data/veripromiseesgdataset/`
（見 `research/README.md`）。
