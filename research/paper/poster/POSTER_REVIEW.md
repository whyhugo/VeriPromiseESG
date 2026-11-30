# 海報修改建議（P1：高度建議修改）

對照版本：同學提供的新版海報（標題「Multi-Task Ensembles and Label-Hierarchy Error Analysis for Traditional Chinese ESG Promise Verification」）。
核對依據：論文目前版本（8 頁）與 `research/output/batch3_runs.md`。

新版已修正上一輪指出的所有數字錯誤：主分數、各子任務分數、相對增幅、RoBERTa-only 0.6507、硬體與軟體版本、三個分析框的數字和三條結論都和論文一致。以下只列仍然**高度建議修改**的三項。

---

## P1-1　分析 b：大字數字是「理想上限」，容易被讀成系統的實際提升；論文的核心錯誤分析沒有出現

**問題**

- 框 b 的大字「+0.0930」，是**用正確答案**（gold evidence status）當閘門時，evidence quality 能提升的量。它是診斷用的理想上限（oracle），不是系統做得到的提升。海報只用小字寫「gold evidence status as the gate」，站在遠處只看大字的人，很容易誤以為「我們的方法讓分數提升 0.093」。
- 海報標題寫的是「Label-Hierarchy Error Analysis」，但論文最核心的錯誤分析沒有出現：下層任務的錯誤裡，有多少是「該不該填 N/A」判斷錯（閘門錯誤），有多少是選錯類別（內容錯誤）。

**建議**

1. 大字換成閘門錯誤的占比，例如「**68%**」，下方寫「of evidence-quality errors are N/A decisions（gate errors）」。
2. 放入已經畫好的堆疊長條圖 `research/paper/poster/poster_panel_b.pdf`。圖中三個任務各自分成：錯判成 N/A、錯判成有內容、選錯類別。右側閘門錯誤占比：
   - Evidence status：53%
   - Evidence quality：68%
   - Verification timeline：30%
3. 理想上限的數字可以保留，但要降成小字，並明確寫出是 oracle，例如：「Oracle with gold evidence status: 0.4539 → 0.5469 (+0.0930); upper bound, not achievable.」
4. 「About 259 false "evidence exists"…」和「Misleading never predicted」兩句正確，可以保留。空間不夠時，優先保留圖。

數字依據：論文表 5（gate and content errors），三個 seed 平均。

| 任務 | 錯判 N/A | 錯判有內容 | 選錯類別 | 總錯誤 | 閘門錯誤占比 |
|---|---:|---:|---:|---:|---:|
| Evidence status | 62 | 151 | 187 | 400 | 53% |
| Evidence quality | 107 | 265 | 174 | 546 | 68% |
| Verification timeline | 59 | 150 | 493 | 702 | 30% |

---

## P1-2　分析 c：標題說的是調門檻，第三行卻是集成組成的比較；論文的另一項主要發現也沒有放

**問題**

- 框 c 的標題是「Tuning does not transfer」，但第三行「3 backbones vs RoBERTa (3 seeds) +0.0019」比的是集成裡放哪些模型，和調門檻無關。讀者會誤以為它也是調門檻的結果。
- 論文四項貢獻之一「同一個 seed 重跑，分數差異和換 seed 一樣大」，海報上完全沒有出現。這也是「Challenges: split sensitivity」唯一的直接證據。

**建議**（二選一）

- **做法 A（建議）**：框標題改成「Small differences do not hold up」，內容改成兩部分：
  1. 上半放同一個 seed 重跑三次的結果：RoBERTa seed 42 三次訓練是 0.6446、0.6515、0.6528，範圍 0.0082；五個不同 seed 的範圍是 0.0080。
  2. 下半放調門檻的信賴區間。

  兩部分都已經畫在 `research/paper/poster/poster_panel_c.pdf`，可以直接使用。「3 backbones vs RoBERTa」這行移到結果區的小字註腳。
- **做法 B（改動最小）**：保留標題，刪掉第三行。在說明文字最後補一句：「Adding MacBERT and DeBERTa to RoBERTa: +0.0019, 95% interval includes zero.」

---

## P1-3　分析 c 的區間圖太小，遠處看不清楚

**問題**

區間圖的刻度數字（−0.02、0、+0.02）和每條區間線都非常細小。海報一般在一到兩公尺外閱讀，以目前的大小，只看得到右側的數字，看不出區間有沒有跨過 0，而這正是這張圖要傳達的重點。

**建議**

- 刻度文字至少放大到和說明文字一樣大。
- 區間線加粗，點加大。
- 0 的位置畫一條清楚的垂直虛線，橫跨所有行，不要只在其中一行出現。
- 用顏色區分結果：區間跨過 0 的用灰色，區間完全在 0 以下的用青綠色（顯著變差）。`poster_panel_c.pdf` 下半部已經是這個畫法。

---

## 附：圖檔位置

| 圖 | 檔案 | 用途 |
|---|---|---|
| 錯誤組成堆疊長條 | `research/paper/poster/poster_panel_b.pdf` | P1-1 |
| 同 seed 重跑＋調門檻區間 | `research/paper/poster/poster_panel_c.pdf` | P1-2、P1-3 |
| 共用編碼器 vs 拆開架構（五個 seed） | `research/paper/poster/poster_panel_a.pdf` | 選用，可放進框 a |

每張圖都有同名的 `.png` 預覽檔。產生圖檔的程式是 `research/scripts/59_poster_panels.py`。
