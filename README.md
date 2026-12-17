# colab-voice-lipsync

用于在 Google Colab 新开 GPU 实例后，一键恢复 **IndexTTS-2（声音克隆）** 与 **LatentSync 1.6（高清对口型）** 运行环境与模型权重。

## 支持硬件与兼容处理

* 支持 **T4 / L4 / A100 / H100 / G4 (Blackwell)**
* 自动启用 `hf_transfer` 高速拉取 `IndexTeam/IndexTTS-2`（约 5.5 GB）与 `ByteDance/LatentSync-1.6`（约 9.0 GB）到 `/content/work/.../checkpoints`
* 为两个项目分别建立独立的 `uv` 虚拟环境，互不冲突：
  * `/content/work/index-tts/.venv`
  * `/content/work/LatentSync/.venv`（自动将已下架的 `mediapipe==0.10.11` 替换为 `0.10.18`，并通过 `MPLBACKEND=Agg` 避开 Colab 内核后端冲突；遇到 G4 Blackwell 时自动切换 PyTorch `cu128`）

## 一键打开 Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pqf2535482-collab/Google-colab-/blob/main/Colab_Bootstrap_IndexTTS2_LatentSync16.ipynb)

## 在 Colab 中一行命令直接拉取执行

```bash
git clone --depth=1 https://github.com/pqf2535482-collab/Google-colab-.git /content/colab-voice-lipsync && bash /content/colab-voice-lipsync/setup_colab.sh
```
