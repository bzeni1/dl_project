from pathlib import Path

# ===============================
# BASE DIRECTORIES
# ===============================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

OUT_DIR = BASE_DIR / "out"

LOG_DIR = OUT_DIR / "log"
MODEL_DIR = OUT_DIR / "model"
EVAL_DIR = OUT_DIR / "eval"


DATA_DIR = BASE_DIR / "data"
ORIGINAL_DATA_DIR = DATA_DIR / "original"
FINAL_DATA_DIR = DATA_DIR / "final"   

TRAIN_CSV = FINAL_DATA_DIR / "train.csv"
TEST_CSV = FINAL_DATA_DIR / "test.csv"


# Ensure base dirs exist 
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)


# PREPROCESSING CONFIG
# Dataset download
DATASET_ZIP_URL = "https://bmeedu-my.sharepoint.com/:u:/g/personal/gyires-toth_balint_vik_bme_hu/IQDYwXUJcB_jQYr0bDfNT5RKARYgfKoH97zho3rxZ46KA1I?e=iFp3iz&download=1"


# Cleaning rules
MIN_TEXT_LENGTH = 20
MIN_LEAD_TIME = 2.0

# User-based test split
TEST_USERS = {
    "XQEBMQ",
    "A5VHUA",
    "BCLHKC",
    "T989VT",
}

# Folders to ignore during annotation scan
EXCLUDED_FOLDERS = {
    "consensus",
    "sample",
}

# MODEL TRAINING CONFIG
# Hungarian BERT (HuBERT)
MODEL_NAME = "SZTAKI-HLT/hubert-base-cc"

# CPU-optimized but accurate
MAX_LEN = 256
BATCH_SIZE = 8
EPOCHS = 6
LEARNING_RATE = 1e-5
