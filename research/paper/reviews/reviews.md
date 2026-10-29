# 審稿意見（逐字轉錄）

原檔：`「AI CUP Special Session at NTCIR」評語與修改建議_Team_10671.docx`

隊伍名稱：Team_10671
論文名稱：A Multi-Task Ensemble for Traditional Chinese ESG Promise Verification

## 評語

**A 委員**
strong supervised baseline；factorization + oracle error propagation 比 ensemble 本身更有研究價值

**B 委員**
多任務集成系統表現良好；joint-label 與 factorized formulation 的比較，以及上游錯誤分析，都有參考價值。方法新意則較有限。

**C 委員**
以多任務學習與異質模型集成處理繁體中文 ESG 承諾驗證，並透過 factorized formulation 與 oracle analysis 探討階層式任務間的錯誤傳遞，研究設計完整且具實務價值。

## 修改建議

**A 委員**
把 paper story 轉向 factorization 與 hierarchical error propagation；threshold tuning 要保守解讀

**B 委員**
釐清文中 overall Macro-F1 與競賽加權分數的定義；以一致設定檢驗集成增益，並將 oracle gate 的提升明確標為診斷上限。

**C 委員**
建議增加多 seed 重複實驗及 backbone complementarity analysis，以進一步驗證方法效益的穩定性與各模組的獨立貢獻。
