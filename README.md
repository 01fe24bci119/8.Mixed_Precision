# Experiment 8: Mixed Precision Model Training

## 1. Experiment Explanation
Training neural networks in standard **FP32** (32-bit floating point) uses more GPU memory and memory bandwidth than necessary for many forward and backward operations. With **Automatic Mixed Precision (AMP)** (`torch.autocast` with `torch.float16` on CUDA plus `torch.amp.GradScaler`), heavy operations such as convolutions and matrix multiplications can use lower-precision compute while sensitive operations and master weights remain numerically stable.

In this experiment, a CNN is trained across **FP32** and **AMP** modes on an **NVIDIA RTX 4500 Ada Generation** GPU (24.0 GB VRAM, Compute Capability `8.9`, Tensor Cores available) across batch sizes `32`, `64`, `128`, `256`, `512`, `1024`, and `2048` on `MNIST`.

---

## 2. Objective
* Verify GPU hardware, CUDA availability, compute capability, and Tensor Core support.
* Train a shared CNN model in standard **FP32** and with **AMP** (`torch.autocast` + `GradScaler`).
* Sweep batch sizes (`32` to `2048`) to compare average epoch time, peak GPU memory, test accuracy, and maximum batch size that fits.

---

## 3. Technical Stack
* **Language & PyTorch:** Python 3.11, PyTorch `2.14.1+cu126`, `torchvision`
* **GPU & Telemetry:** NVIDIA RTX 4500 Ada Generation (Compute Capability `8.9`, Driver `610.47`, CUDA UMD `13.3`), `nvidia-smi`
* **Visualization:** Matplotlib

---

## 4. Step-by-Step Procedure & Commands

### Step 0: Verify GPU and Environment
Check `nvidia-smi`, install packages, and run `src/step0_check.py`.
```cmd
nvidia-smi
pip install -r requirements.txt
python src/step0_check.py
```
> **Command Explanation:** Confirms the NVIDIA RTX 4500 Ada Generation GPU, compute capability `8.9`, `24.0 GB` memory, and Tensor Core availability.

![NVIDIA-SMI and Pip Check](ss/step0_nvidia_smi_and_pip.png)

![Step 0 GPU Check and Dataset Setup](ss/step0_check_and_lab_common.png)

---

### Step 1: Shared Dataset, Model, and Training Code
Review `src/lab_common.py` (shared dataset loader, CNN `Net`, `evaluate`, `run_experiment`, and `save_result`).
```cmd
python src/lab_common.py
```
> **Command Explanation:** Loads the dataset (`MNIST`), initializes the CNN (`conv1`..`conv4`, max pooling, adaptive average pooling, and linear classifier), and verifies the shared training helper.

---

### Step 2: Train in Standard FP32 (Batch Size 128)
Run `src/step2_fp32.py` to establish the FP32 baseline at batch size `128`.
```cmd
python src/step2_fp32.py
```
> **Command Explanation:** Trains for `5` epochs in FP32 with batch size `128` and appends the result to `results/logs/results.csv` (`avg_epoch_s = 1.018s`, `total_s = 6.1278s`, `final_acc = 98.8%`, `peak_mem_mb = 1650.6` in the latest run).

![FP32 Training Run](ss/step2_fp32_run.png)

---

### Step 3: Inspect `autocast` and Train with AMP (Batch Size 128)
Inspect `torch.autocast` output types using `src/step3_see_autocast.py` and run AMP training with `src/step3_amp.py`.
```cmd
python src/step3_see_autocast.py
python src/step3_amp.py
```
> **Command Explanation:** Shows model parameters stored in `torch.float32` while autocast outputs are computed in `torch.float16`, then runs 5-epoch AMP training at batch size `128`.

![Autocast Dtype Check and AMP Run](ss/step3_autocast_and_amp_run.png)

![NVIDIA-SMI During Active Training](ss/nvidia_smi_active_99_util.png)

---

### Step 4: Batch Size Sweep (32 to 2048)
Run `src/step4_batch_sweep.py` across batch sizes `32, 64, 128, 256, 512, 1024, 2048` in both `FP32` and `AMP`.
```cmd
python src/step4_batch_sweep.py
```
> **Command Explanation:** Sweeps batch sizes from `32` to `2048` for both `FP32` and `AMP`, recording average epoch time, total time, final accuracy, and peak GPU memory.

![Batch Sweep Output 1](ss/step4_batch_sweep_part1.png)

![Batch Sweep Output 2](ss/step4_batch_sweep_part2.png)

![Batch Sweep Output 3](ss/step4_batch_sweep_part3.png)

![Batch Sweep Output 4](ss/step4_batch_sweep_part4.png)

![Batch Sweep Output 5](ss/step4_batch_sweep_part5.png)

![Batch Sweep Output 6](ss/step4_batch_sweep_part6.png)

---

### Step 5: Compare Results and Generate Chart
Run `src/step5_compare.py` to print summary comparisons and generate `comparison.png`.
```cmd
python src/step5_compare.py
```
> **Command Explanation:** Aggregates results by mode and batch size, computes speed-up, memory savings, and accuracy difference, identifies the largest batch size that fits, and generates the comparison chart.

![Comparison Output 1](ss/step5_compare_part1.png)

![Comparison Output 2](ss/step5_compare_part2.png)

![Comparison Output 3](ss/step5_compare_part3.png)

![Comparison Output 4](ss/step5_compare_part4.png)

---

## 5. Results Tables

### Table 1: System Details
| Item | Value |
| :--- | :--- |
| **GPU name** | NVIDIA RTX 4500 Ada Generation |
| **GPU memory (GB)** | 24.0 GB |
| **Compute capability** | 8.9 |
| **Tensor Cores available?** | Yes (Compute capability >= 7.0) |
| **PyTorch version** | 2.14.1+cu126 |
| **Dataset used** | MNIST |

### Table 2: FP32 vs. Mixed Precision (Batch Size 128 — Latest Runs in `results.csv`)
| Metric | FP32 | AMP | Change (AMP vs FP32) |
| :--- | :---: | :---: | :---: |
| **Average time per epoch (s)** | 1.018 s | 1.2009 s | 0.85x (slower at batch 128) |
| **Total training time (s)** | 6.1278 s | 18.6886 s | +12.5608 s |
| **Final test accuracy (%)** | 98.8% | 98.56% | -0.24 percentage points |
| **Peak GPU memory (MB)** | 1650.6 MB | 703.15 MB | -57.4% (-947.45 MB saved) |

### Table 3: Batch Size Sweep (Latest Run per Mode & Batch Size in `results.csv`)
| Batch size | FP32 time (s) | FP32 mem (MB) | FP32 acc (%) | AMP time (s) | AMP mem (MB) | AMP acc (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **32** | 3.1378 | 1651.57 | 99.12 | 6.4252 | 702.68 | 99.05 |
| **64** | 2.1616 | 680.03 | 98.19 | 2.0011 | 438.4 | 98.88 |
| **128** | 1.018 | 1650.6 | 98.8 | 1.2009 | 703.15 | 98.56 |
| **256** | 1.2229 | 1211.85 | 98.36 | 0.7321 | 618.89 | 98.51 |
| **512** | 1.384 | 1922.24 | 98.48 | 0.7463 | 602.0 | 98.13 |
| **1024** | 1.4887 | 3342.01 | 97.13 | 0.8083 | 1335.91 | 97.38 |
| **2048** | 1.4634 | 6177.55 | 95.2 | 0.8411 | 2293.19 | 95.8 |

### Table 4: Largest Batch Size That Fits in GPU Memory
| Mode | Largest batch size that fits | Peak memory at that size (MB) |
| :--- | :---: | :---: |
| **FP32** | 2048 | 6177.55 MB |
| **AMP** | 2048 | 2293.19 MB |

---

## 6. Comparison Chart

![Time per epoch and Peak GPU memory comparison](results/graphs/comparison.png)

### Simple Explanation of the Chart
* **Time per epoch (s):** Shows epoch time dropping sharply as batch size increases from `32` to `256`, and at larger batch sizes (`256`, `512`, `1024`, `2048`) `AMP` runs noticeably faster per epoch than `FP32` (for example, `0.7321 s` vs. `1.2229 s` at batch size `256` and `0.8411 s` vs. `1.4634 s` at batch size `2048`).
* **Peak GPU memory (MB):** Shows `AMP` using substantially less peak GPU memory than `FP32` across batch sizes—such as `2293.19 MB` vs. `6177.55 MB` at batch size `2048`.

---

## 7. Folder Structure

```text
Experiment_8_Mixed_Precision/
├── src/
│   ├── step0_check.py
│   ├── lab_common.py
│   ├── step2_fp32.py
│   ├── step3_see_autocast.py
│   ├── step3_amp.py
│   ├── step4_batch_sweep.py
│   └── step5_compare.py
├── ss/
│   ├── step0_nvidia_smi_and_pip.png
│   ├── step0_check_and_lab_common.png
│   ├── step2_fp32_run.png
│   ├── step3_autocast_and_amp_run.png
│   ├── step4_batch_sweep_part1.png
│   ├── step4_batch_sweep_part2.png
│   ├── step4_batch_sweep_part3.png
│   ├── step4_batch_sweep_part4.png
│   ├── step4_batch_sweep_part5.png
│   ├── step4_batch_sweep_part6.png
│   ├── step5_compare_part1.png
│   ├── step5_compare_part2.png
│   ├── step5_compare_part3.png
│   ├── step5_compare_part4.png
│   ├── comparison_viewer.png
│   ├── nvidia_smi_active_99_util.png
│   └── nvidia_smi_43_util.png
├── results/
│   ├── graphs/
│   │   └── comparison.png
│   └── logs/
│       ├── results.csv
│       └── latest_summary.csv
├── .gitignore
├── requirements.txt
└── README.md
```
