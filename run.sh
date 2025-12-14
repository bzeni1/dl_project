#!/usr/bin/env bash
set -euo pipefail

mkdir -p log

LOG_FILE="log/run.log"

echo "============================================" | tee -a "$LOG_FILE"
echo "[PIPELINE] STARTED at $(date)" | tee -a "$LOG_FILE"
echo "============================================" | tee -a "$LOG_FILE".
echo "" | tee -a "$LOG_FILE"
echo "[STEP 1] DATA PREPROCESSING" | tee -a "$LOG_FILE"
echo "--------------------------------------------" | tee -a "$LOG_FILE"
python -m src.01-data-preprocessing 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "[STEP 2] TRAINING" | tee -a "$LOG_FILE"
echo "--------------------------------------------" | tee -a "$LOG_FILE"
python -m src.02-training 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "[STEP 3] EVALUATION" | tee -a "$LOG_FILE"
echo "--------------------------------------------" | tee -a "$LOG_FILE"
python -m src.03-evaluation 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "[STEP 4] INFERENCE" | tee -a "$LOG_FILE"
echo "--------------------------------------------" | tee -a "$LOG_FILE"
python -m src.04-inference 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "============================================" | tee -a "$LOG_FILE"
echo "[PIPELINE] FINISHED SUCCESSFULLY at $(date)" | tee -a "$LOG_FILE"
echo "============================================" | tee -a "$LOG_FILE"
