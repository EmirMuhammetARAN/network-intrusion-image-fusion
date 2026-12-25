"""Shared settings for the Proje1a pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_FILE = DATA_DIR / "CICIDS_Flow.parquet"
WORK_DIR = ROOT / "cikti"  # all generated arrays, results and figures
FIG_DIR = WORK_DIR / "sekiller"
RES_DIR = WORK_DIR / "sonuclar"

WINDOW = 32  # flows per traffic window -> 32x32 images
SPLIT = (0.70, 0.15, 0.15)  # chronological train / val / test
BENIGN_CAP = {"train": 7000, "val": 1500, "test": 1500}  # benign windows kept per split

# Original CICIDS2017 label -> traffic category used in this study.
CATEGORY = {
    "BENIGN": "Normal",
    "DDoS": "DDoS",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "PortScan": "PortScan",
    "Bot": "Botnet",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Web Attack – Brute Force": "WebAttack",
    "Web Attack – XSS": "WebAttack",
    "Web Attack – Sql Injection": "WebAttack",
    "Web Attack – SQL Injection": "WebAttack",
    # Heartbleed (11 flows) and Infiltration (36 flows) are too small for 32-flow windows.
}
CLASSES = ["Normal", "DDoS", "DoS", "PortScan", "Botnet", "BruteForce", "WebAttack"]

# 24 numeric features, 8 per RGB channel.
RED = [
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Packet Length Mean",
    "Max Packet Length",
]  # size / volume
GREEN = [
    "Flow Duration",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Fwd IAT Mean",
    "Bwd IAT Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
]  # temporal
BLUE = [
    "destination_port",
    "protocol",
    "FIN Flag Count",
    "SYN Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
]  # protocol / connection
FEATURES = RED + GREEN + BLUE

RP_EPS_GRID = [0.05, 0.10, 0.20]  # recurrence threshold, chosen on the validation set

# Training settings (same for every deep model).
EPOCHS = 30
BATCH = 32
LR = 1e-3
SEEDS = [0, 1, 2]
