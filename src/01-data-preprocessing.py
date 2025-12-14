# ============================================================
# IMPORTS
# ============================================================

import os
import json
import shutil
import zipfile
import requests
from pathlib import Path
import pandas as pd

from src.config import (
    DATASET_ZIP_URL,
    ORIGINAL_DATA_DIR,
    FINAL_DATA_DIR,
    MIN_TEXT_LENGTH,
    MIN_LEAD_TIME,
    TEST_USERS,
    EXCLUDED_FOLDERS,
    LOG_DIR,
)

from src.utils import setup_logger

logger = setup_logger(
    name="preprocess",
    log_file=LOG_DIR / "run.log",
)

logger.info("===== [PREPROCESS] Script Started =====")


# HELPERS
def download_and_extract_zip(url: str, output_folder: Path):
    logger.info("Downloading dataset from configured source")

    response = requests.get(url, allow_redirects=True, stream=True)
    response.raise_for_status()

    tmp_zip = output_folder.parent / "dataset_tmp.zip"
    with open(tmp_zip, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    if output_folder.exists():
        shutil.rmtree(output_folder)

    output_folder.mkdir(parents=True, exist_ok=True)

    logger.info("Extracting ZIP...")
    with zipfile.ZipFile(tmp_zip, "r") as z:
        z.extractall(output_folder)

    tmp_zip.unlink(missing_ok=True)
    logger.info("Extraction completed successfully")


def extract_label_numeric(label_text: str):
    if not isinstance(label_text, str):
        return None
    try:
        return int(label_text.split("-")[0])
    except Exception:
        return None


def parse_single_json(json_path: Path, student_code: str):
    rows = []

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            data = [data]

        for task in data:
            if not task.get("annotations"):
                continue

            text = task.get("data", {}).get("text", "")
            if not text:
                continue

            for ann in task["annotations"]:
                result = ann.get("result", [])
                if not result:
                    continue

                label_text = result[0]["value"]["choices"][0]
                label_num = extract_label_numeric(label_text)
                if label_num is None:
                    continue

                lead_time = ann.get("lead_time")
                try:
                    lead_time = float(lead_time)
                except Exception:
                    lead_time = None

                rows.append({
                    "student_code": student_code,
                    "text": text,
                    "label": label_num,
                    "lead_time": lead_time,
                })

    except Exception as e:
        logger.error(f"Failed to parse {json_path}: {e}")

    return rows


# MAIN AGGREGATION
def aggregate_all_annotations():
    logger.info("=== Aggregation started ===")

    download_and_extract_zip(DATASET_ZIP_URL, ORIGINAL_DATA_DIR)

    root = ORIGINAL_DATA_DIR
    ltd = ORIGINAL_DATA_DIR / "legaltextdecoder"
    if ltd.exists() and ltd.is_dir():
        root = ltd

    logger.info(f"Scanning annotation root: {root}")

    all_rows = []

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue

        fname = folder.name.strip()

        if fname.lower() in EXCLUDED_FOLDERS:
            logger.warning(f"Skipping excluded folder: {fname}")
            continue

        logger.info(f"Processing annotator: {fname}")

        json_files = list(folder.glob("*.json"))
        if not json_files:
            logger.warning(f"No JSON files in {fname}")
            continue

        for jf in json_files:
            all_rows.extend(parse_single_json(jf, fname))

    if not all_rows:
        logger.error("No labeled data found. Exiting.")
        return

    df = pd.DataFrame(all_rows)
    logger.info(f"Extracted {len(df)} raw annotation rows")

    
    # CLEANING
    before = len(df)
    df = df[df["text"].str.len() >= MIN_TEXT_LENGTH]
    logger.info(f"Removed {before - len(df)} rows due to short text")

    before = len(df)
    df = df[df["lead_time"].fillna(0) >= MIN_LEAD_TIME]
    logger.info(f"Removed {before - len(df)} rows due to lead_time")

    df = df[["text", "label", "student_code"]]

    
    # TRAIN / TEST SPLIT (BY USER)
    logger.info(f"Test users: {TEST_USERS}")

    test_df = df[df["student_code"].isin(TEST_USERS)].copy()
    train_df = df[~df["student_code"].isin(TEST_USERS)].copy()

    train_df = train_df[["text", "label"]]
    test_df = test_df[["text", "label"]]

    FINAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_path = FINAL_DATA_DIR / "train.csv"
    test_path = FINAL_DATA_DIR / "test.csv"

    train_df.to_csv(train_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    logger.info(f"Saved TRAIN → {train_path} ({len(train_df)} rows)")
    logger.info(f"Saved TEST  → {test_path} ({len(test_df)} rows)")
    logger.info("===== Preprocessing completed successfully =====")


if __name__ == "__main__":
    aggregate_all_annotations()
    