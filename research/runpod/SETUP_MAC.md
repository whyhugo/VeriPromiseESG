# 從這台 Mac 使用 RunPod

`rp.ps1` 是之前在 Windows 上透過 `ssh.runpod.io` 代理連線用的。那種連線不支援
scp 與遠端指令，所以腳本得用 base64 分段傳檔。這份說明改用 **pod 直接開放的
TCP SSH 埠**：可以直接 `ssh`、`scp`、`rsync`，不再需要那些變通手法。

## 1. SSH 金鑰（只需做一次）

這台 Mac 已經有金鑰 `~/.ssh/id_ed25519`（指紋 `SHA256:Wyejq6…RK4`），不需要再產生。

1. 在終端機印出公鑰：

   ```bash
   cat ~/.ssh/id_ed25519.pub
   ```

2. RunPod console → **Settings → SSH Public Keys**，把整行貼上並儲存。如果之前
   Windows 用的是另一把金鑰，兩把都留著即可，一行一把。
3. 金鑰在 **pod 建立時**寫入，所以要先加金鑰，再開 pod。

私鑰（沒有 `.pub` 的那個檔）不要上傳、不要貼到任何地方。

## 2. 開什麼

| 項目 | 建議 |
|---|---|
| 磁碟 | 不需要 network volume（它會把 pod 綁在單一資料中心，較難找到 3 張同型號的卡）。每個 pod 設 Container Disk 30 GB、Volume Disk 50 GB（掛在 `/workspace`）即可。結果跑完就 rsync 回本機 |
| GPU | 同一組比較的所有 run 都用**同一種 GPU**。RoBERTa-large、長度 384、bs 16、fp16 用 24 GB 就夠。截止日前時間比錢緊，建議 **3 個 pod 平行跑**（一個 seed 一個 pod）。RTX 4090 便宜、約為 TITAN RTX 的兩倍快；A100 或 H100 更快。價格以 console 為準 |
| Template | RunPod PyTorch（CUDA 12.x 那一版） |
| 連線設定 | 確認 **Expose TCP Ports** 有 `22`，並勾選 SSH 存取。開好後，pod 頁面的 Connect 會顯示 `ssh root@<IP> -p <PORT>` |
| 環境變數 | 需要的話設 `HF_TOKEN`（下載模型比較快）。只設在 pod 上，不要寫進 repo |

## 3. 連線與傳檔

```bash
ssh root@<IP> -p <PORT> -i ~/.ssh/id_ed25519
```

本機的 commit 還沒 push，所以用 rsync 把工作目錄送上去，不要在 pod 上 `git clone`：

```bash
rsync -avz --exclude .git -e "ssh -p <PORT> -i ~/.ssh/id_ed25519" /Users/whyhugo/Developer/ai-cup/VeriPromiseESG/ root@<IP>:/workspace/VeriPromiseESG/
```

結果拿回來：

```bash
rsync -avz -e "ssh -p <PORT> -i ~/.ssh/id_ed25519" root@<IP>:/workspace/VeriPromiseESG/experiments/ /Users/whyhugo/Developer/ai-cup/VeriPromiseESG/experiments/
```

長時間的訓練放在 `tmux` 或 `nohup` 裡跑，SSH 斷線才不會中斷訓練。

## 4. 交給 Claude 操作

把每個 pod 的 `IP` 和 `PORT` 貼給 Claude，它就能從這台 Mac 直接 ssh 上去：建環境、
送程式、啟動與監看訓練、把結果拉回來。

## 5. 跑修稿實驗

`research/runpod/run_seed.sh` 是一個 pod 要跑的全部內容（J、D、C、A1、A3，見
`research/paper/EXPERIMENT_LOG.md` 第一批）。三個 pod 各給一個初始化 seed，fold 切分都固定用 42。
rsync 會把 `data/veripromiseesgdataset/`（test gold）一起送上去。

```bash
pip install -q "transformers>=4.30" scikit-learn pandas
bash research/runpod/run_seed.sh 42 --smoke     # 約 10 分鐘，先確認整條流程能跑完
tmux new -d -s run "bash research/runpod/run_seed.sh 42 --with-jw --stop-after 2 2>&1 | tee -a experiments/run_s42.log; echo EXIT \${PIPESTATUS[0]} >> experiments/run_s42.log"
```

`--stop-after 2`：腳本結束（不論成功或失敗）兩小時後，pod 會自己 stop。stop 之後
`/workspace` 還在，只按磁碟計費。如果需要 pod 繼續開著，就建立
`experiments/KEEP_ALIVE`。log 用 `tee -a`，重跑時舊的 log 才不會被覆蓋。

開跑後，在 Mac 上每個 pod 各開一個監看：

```bash
bash research/runpod/watch_pull.sh <IP> <PORT> rev_s42   # 第一批的版面，見 §6 的說明
```

它每 5 分鐘讀一次 log。跑完（`EXIT 0`）時，會把結果拉回本機、比對檔案數和位元組數，
一致才 terminate pod。出錯、log 有 Traceback 或 OOM、或連續 3 次連不上時，它會立刻
結束，pod 不動。這個腳本要用 `bash` 跑，不要把迴圈直接貼進 zsh：zsh 不會把
`$var` 拆成多個字，之前的 inline 監看就是因為這樣一直沒觸發。

另外兩個 pod 分別用 `13` 和 `77`，不加 `--with-jw`。每一步完成時會寫一個 `.done`
標記；pod 中斷後重跑同一行指令，就會跳過已完成的步驟，腳本 13、14 也會從最後完成的
fold 接續。結果都在 `experiments/rev_s<seed>/`。每個 test 機率檔存好後，checkpoint
就會刪掉，以節省磁碟。

## 6. 第二批（`run_batch2.sh`）：跑完自己上傳、自己關，Mac 不必開著

五個 pod 各跑一個編號（內容見腳本開頭的註解；research/paper/EXPERIMENT_LOG.md 第二批）。fold 一樣固定用 42。

**HF token（每批 pod 做一次）**：在 HF 的 Settings → Access Tokens 建一個對
`whyhugo/VeriPromiseESG-ntcir19`（dataset repo）有 write 權限的 token，然後在 Mac 上：

```bash
bash research/runpod/push_hf_token.sh <IP1>:<PORT1> <IP2>:<PORT2> ...
```

token 只寫進每個 pod 的 container disk（`/root/.cache/huggingface/token`），pod terminate
就消失；不寫在 Mac，也不寫在可能是 network volume 的 `/workspace`。

**開跑**：

```bash
bash research/runpod/run_batch2.sh 1 --smoke     # 冒煙測試，含一次上傳與驗證，pod 不會被關
tmux new -d -s run "bash research/runpod/run_batch2.sh 1 2>&1 | tee -a experiments/run_b2_p1.log; echo EXIT \${PIPESTATUS[0]} >> experiments/run_b2_p1.log"
```

**結束時**：
- 成功：`hf_upload.py` 把 `experiments/b2_p<n>/` 和 log 打包成 `runs/b2_p<n>.tar.gz` 上傳，
  再下載回來比對 SHA-256，一致才 `runpodctl remove pod`。
- 失敗（訓練或上傳）：0.25 小時後自動 stop（`--stop-after` 可改）。stop 後只收磁碟費，結果
  還在 `/workspace`；要它不 stop，就建立 `experiments/KEEP_ALIVE`。

**拿回結果**（任何時候，在 Mac 上）：

```bash
bash research/runpod/pull_from_hf.sh
```

下載、比對校驗碼、解到 `experiments/b2_p<n>/`。還沒上傳的會顯示「not on the Hub yet」。

**之後要到 console 確認**：沒有殘留的 pod（失敗而 stop 的）；network volume 不會跟著 pod
刪除，不再需要時要手動刪。

### 第三批（`run_batch3.sh`）

流程與第二批相同，只是六台、編號 1–6（內容見腳本開頭；research/paper/EXPERIMENT_LOG.md 第三批）：

```bash
bash research/runpod/run_batch3.sh 1 --smoke
tmux new -d -s run "bash research/runpod/run_batch3.sh 1 2>&1 | tee -a experiments/run_b3_p1.log; echo EXIT \${PIPESTATUS[0]} >> experiments/run_b3_p1.log"
```

`pull_from_hf.sh` 不帶參數時拉 `b3_p1` … `b3_p6`。

## 7. 用完

- 實驗跑完、結果拉回來之後，就 **Terminate pod**。pod 開著就持續計費。
- Network volume 關機後仍按容量計費，論文定稿後再刪。
