# ============================================================
# TF-IDF + Logistic Regression BASELINE
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.config import (
    TRAIN_CSV,
    MODEL_DIR,
    LOG_DIR,
)
from src.utils import setup_logger

# ============================================================
# LOGGING
# ============================================================

LOG_DIR.mkdir(parents=True, exist_ok=True)
log_file = LOG_DIR / "base_run.log"

logger = setup_logger("tfidf_baseline", log_file=log_file)
logger.info("===== TF-IDF + Logistic Regression BASELINE =====")

# ============================================================
# LOAD DATA
# ============================================================

logger.info(f"Loading data from: {TRAIN_CSV}")
df = pd.read_csv(TRAIN_CSV)

assert "text" in df.columns, "Missing 'text' column"
assert "label" in df.columns, "Missing 'label' column"

logger.info(f"Total samples: {len(df)}")
logger.info(f"Label distribution:\n{df['label'].value_counts().sort_index()}")

# Convert labels 1–5 → 0–4
X = df["text"].astype(str)
y = df["label"].astype(int) - 1

# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42,
    stratify=y,
)

logger.info(f"Train size: {len(X_train)}")
logger.info(f"Validation size: {len(X_val)}")

# ============================================================
# TF-IDF VECTORIZATION
# ============================================================

logger.info("Vectorizing text with TF-IDF")

vectorizer = TfidfVectorizer(
    max_features=50_000,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.9,
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

logger.info(f"TF-IDF matrix shape: {X_train_tfidf.shape}")

# ============================================================
# MODEL
# ============================================================

logger.info("Training Logistic Regression classifier")

clf = LogisticRegression(
    max_iter=1000,
    n_jobs=1,
    class_weight="balanced",
    solver="lbfgs",
    multi_class="multinomial",
)

clf.fit(X_train_tfidf, y_train)

# ============================================================
# EVALUATION
# ============================================================

logger.info("Evaluating on validation set")

y_pred = clf.predict(X_val_tfidf)

acc = accuracy_score(y_val, y_pred)
logger.info(f"Validation accuracy: {acc:.4f}")

logger.info("Classification report:")
logger.info(
    classification_report(
        y_val,
        y_pred,
        digits=4,
        target_names=[f"Class {i}" for i in range(1, 6)],
    )
)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_val, y_pred)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
cm_path = MODEL_DIR / "confusion_matrix_tfidf_baseline.png"

plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("TF-IDF Baseline – Confusion Matrix (Validation)")
plt.colorbar()

tick_marks = np.arange(5)
plt.xticks(tick_marks, [str(i) for i in range(1, 6)])
plt.yticks(tick_marks, [str(i) for i in range(1, 6)])

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.ylabel("True label")
plt.xlabel("Predicted label")
plt.tight_layout()
plt.savefig(cm_path, dpi=150)
plt.close()

logger.info(f"Confusion matrix saved to: {cm_path}")
logger.info(f"Baseline log saved to: {log_file}")

logger.info("===== BASELINE FINISHED =====")
