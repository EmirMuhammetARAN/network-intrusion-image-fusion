# Network Intrusion Detection with Image Representations and Adaptive Fusion

Course project for BMT426 Image Processing. CICIDS2017 network flows are grouped into windows of
32 flows, and each window is converted into three 32×32 images: RGB mapping, Gramian Angular Field
(GAF) and Recurrence Plot (RP). A small CNN extracts features from each image. The features are
combined by concatenation, equal weighting or learned per-sample weights (adaptive fusion), and
compared with Random Forest and XGBoost.

![RGB, GAF and RP images of one test window per class](cikti/sekiller/sekil10_ornekler.png)

## Results

Macro F1 on 4,105 test windows, mean ± standard deviation over three seeds.

| Model | Binary | 7 classes |
|---|---|---|
| Random Forest | 0.992 ± 0.000 | 0.853 ± 0.000 |
| XGBoost | 0.971 ± 0.000 | 0.852 ± 0.000 |
| RGB + CNN | 0.998 ± 0.001 | 0.838 ± 0.007 |
| GAF + CNN | 0.979 ± 0.002 | 0.785 ± 0.028 |
| RP + CNN | 0.897 ± 0.015 | 0.676 ± 0.017 |
| Concatenation Fusion | 0.982 ± 0.005 | 0.820 ± 0.005 |
| Equal Weight Fusion | 0.990 ± 0.006 | 0.830 ± 0.010 |
| Adaptive Fusion | 0.985 ± 0.011 | 0.763 ± 0.039 |

- RGB + CNN is the best model for separating normal traffic from attacks. Random Forest is the best
  for identifying the attack type.
- Fusion did not outperform the RGB model. The adaptive gate often favoured GAF over the stronger
  RGB branch, and its scores vary between seeds.
- Botnet and WebAttack have only 9 and 10 test windows, so their scores are unreliable. Every model
  except XGBoost scored zero F1 on Botnet.

## Method

- **Split:** each original label is split chronologically into 70% train, 15% validation and 15% test.
- **Scaling:** signed log followed by min-max scaling, fitted on training flows only.
- **Features:** 24 flow features, 8 per colour channel (size, timing, protocol).
- **Training:** Adam, learning rate 0.001, batch size 32, 30 epochs, class-weighted cross-entropy.
  The epoch with the best validation macro F1 is evaluated on the test set.
- **Benign traffic** is subsampled to 7,000 / 1,500 / 1,500 windows.

## Setup

Python 3.12 is required. The commands below are for Windows PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

For GPU training, install PyTorch from `https://download.pytorch.org/whl/cu124` first. Training needs
about 1.2 GB of GPU memory and falls back to the CPU when no GPU is available.

Download `Network-Flows/CICIDS_Flow.parquet` from the
[Hugging Face mirror](https://huggingface.co/datasets/rdpahalavan/CIC-IDS2017) and place it in `data/`.
This mirror is already cleaned: it holds 2,827,677 of the 2,830,743 original flows. The original has
2,867 rows with missing or infinite values; the cleaning step here therefore finds none to drop.
The original dataset is published by the
[Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html).

## Usage

Run the steps in order:

```powershell
cd kod
..\.venv\Scripts\python s1_prepare.py
..\.venv\Scripts\python s2_images.py
..\.venv\Scripts\python s3_train_cnn.py
..\.venv\Scripts\python s4_baselines.py
..\.venv\Scripts\python s5_figures.py
```

Steps 3 and 4 skip runs already stored in `cikti/sonuclar/`. Delete `cnn_runs.json` and
`baseline_runs.json` there to train from scratch.

## Structure

| Path | Content |
|---|---|
| `kod/config.py` | Paths, features and training settings |
| `kod/s1_prepare.py` | Cleaning, chronological split, scaling and windowing |
| `kod/s2_images.py` | RGB, GAF and RP conversion |
| `kod/models.py` | CNN branch and fusion model |
| `kod/s3_train_cnn.py` | CNN, fusion and ablation experiments |
| `kod/s4_baselines.py` | Random Forest and XGBoost |
| `kod/s5_figures.py` | Figures and summary tables |
| `kod/common.py` | Data loading, metrics and result storage |
| `cikti/pencere_listesi.csv` | Split, label, time range and first/last flow of every window |
| `cikti/` | Stored results and figures |
