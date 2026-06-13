

# [EACL 2026 Main] SCoPE VLM: Selective Context Processing for Efficient Document Navigation in Vision-Language Models

<p align="center">
  <img src="images/banner.png" alt="SCoPE VLM Banner" style="width: 100%;">
</p>

<p align="center">
  <a href="https://www.arxiv.org/abs/2510.21850" target="_blank"><img src="https://img.shields.io/badge/arXiv-2510.21850-red"></a>
  <a href="https://huggingface.co/datasets/Gyubeum/SCoPE/tree/main" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face%20-Dataset-orange"></a>
  <a href="https://huggingface.co/YeMoKoo" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face%20-Dataset-orange"></a>
  <a href="https://github.com/glim-arc/SCoPE-VLM" target="_blank"><img src="https://img.shields.io/badge/Code-GitHub-brightgreen"></a>
</p>

---

### ✨ News

* **01/2026** - **SCoPE VLM** has been accepted to **[EACL 2026](https://aclanthology.org/2026.eacl-long.6/) Main Conference**! See you in Rabat, Morocco!
* **10/2025** - Our paper is available on [arXiv](https://www.arxiv.org/abs/2510.21850).

---

## 📖 Overview

<p align="center">
  <img src="images/pipeline.png" alt="SCoPE VLM Architecture" style="width: 95%;">
</p>

<p align="center">
  <img src="images/performance_comparison.png" alt="Performance Comparison" style="width: 95%;">
</p>

**SCoPE VLM** is a novel Vision-Language Model designed for efficient document navigation through **Selective Context Processing**. By intelligently selecting relevant visual contexts throughout agentic reasoning, SCoPE VLM significantly reduces computational overhead while maintaining high accuracy in document understanding tasks.

---

## 📂 Directory Layout

| Path | Description |
| :--- | :--- |
| `train/` | Source code for training SCoPE VLM (SFT & EGRPO). |
| `evaluation/` | Scripts and utilities for evaluating on various benchmarks. |
| `scripts/` | Shell scripts for launching training and evaluation jobs. |
| `train/src/open_r1/` | Contains modified `vllm_serve.py` for multi-modal inference support. |

---

## 🛠️ Installation

SCoPE VLM uses separate environments for training and evaluation to ensure dependency stability.

### 1. Training Environment (`scope_vlm_train`)

```bash
conda create -n scope_vlm_train python=3.11
cd ./train
pip install -e .
```

> [!IMPORTANT]
> **VLLM Setup:** You must replace the default TRL script with our modified version to support multi-modal inference.
> ```bash
> # Assuming TRL is installed in your environment path
> cp ./train/src/open_r1/vllm_serve.py /path/to/your/site-packages/trl/scripts/vllm_serve.py
> ```

### 2. Evaluation Environment (`scope_vlm_eval`)

```bash
conda create -n scope_vlm_eval python=3.10
cd ./evaluation
pip install -e .
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
pip install qwen-vl-utils --no-deps
pip install flash-attn==2.7.3 --no-build-isolation
pip install pynvml==12.0.0
```

---

## 🚀 Usage

### Training

We support **Supervised Fine-Tuning (SFT)** and **EGRPO (Episodic Group Relative Policy Optimization)**.
*Note: Currently, we support a single process for gradient updates and unlimited GPUs for inference using VLLM (num_process=1 for EGRPO).*

| Type | Command | Description |
| :--- | :--- | :--- |
| **SFT** | `sh ./scripts/sft.sh` | Run standard Supervised Fine-Tuning. |
| **EGRPO** | `sh ./scripts/egrpo.sh` | Run EGRPO training. |

### Evaluation

Evaluate the model across multiple document understanding benchmarks.

| Benchmark | Command |
| :--- | :--- |
| **DoCVQA** | `sh DocVQA.sh` |
| **DUDE** | `sh DUDE.sh` |
| **M3DocVQA** | `sh M3DocVQA.sh` |
| **MPDocVQA** | `sh MP-DocVQA.sh` |
| **MMLongBench** | `sh MMLongBench.sh` |
| **SlideVQA** | `sh SlideVQA.sh` |

---

## 🖥️ GUI Control Experiments

We provide a specialized setup for GUI control experiments.

**1. Data Preparation**
Download the dataset from [Google Drive](https://drive.google.com/file/d/12xOV2m62fBUFLhMcWIsFiC6zwV7a2RhI/view).

**2. Training & Evaluation **

| Stage | Command |
| :--- | :--- |
| **Train** | `sh aitz_sft.sh` |
| **Inference** | `sh test.sh` |
| **Evaluate** | `sh eval.sh` |

---

## 📜 Citation

If you find this work useful, please cite our paper:

```bibtex
@misc{lim2025scopevlmselectivecontext,
      title={SCoPE VLM: Selective Context Processing for Efficient Document Navigation in Vision-Language Models}, 
      author={Gyubeum Lim and Yemo Koo and Vijay Krishna Madisetti},
      year={2025},
      eprint={2510.21850},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={[https://arxiv.org/abs/2510.21850](https://arxiv.org/abs/2510.21850)}, 
}
```

---

## 🤝 Contact

For any questions or inquiries, please contact:
**Gyubeum Lim** - [glim36@gatech.edu](mailto:glim36@gatech.edu)
**Yemo Koo** - [yemoyemo010831@gmail.com](mailto:yemoyemo010831@gmail.com)
