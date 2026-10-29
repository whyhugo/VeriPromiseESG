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
| Network Volume | 先建一個約 50 GB 的 volume，放 HF 模型快取和實驗輸出。pod 關掉後資料還在，多個 pod 也能共用。volume 綁定資料中心，選一個有目標 GPU 庫存的資料中心 |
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

## 5. 用完

- 實驗跑完、結果拉回來之後，就 **Terminate pod**。pod 開著就持續計費。
- Network volume 關機後仍按容量計費，論文定稿後再刪。
