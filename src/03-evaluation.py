import warnings
warnings.filterwarnings("ignore")

from transformers import logging as hf_logging
hf_logging.set_verbosity_error()

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import AutoTokenizer, AutoModel

from src.config import (
    TRAIN_CSV,
    TEST_CSV,
    MAX_LEN,
    BATCH_SIZE,
    MODEL_NAME,
    MODEL_DIR,
    LOG_DIR,
    EVAL_DIR,
)

from src.utils import setup_logger



logger = setup_logger(
    name="evaluation",
    log_file=LOG_DIR / "run.log",
)

logger.info("===== [EVALUATION] Script Started =====")


# DATASET
class TextDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.texts = df["text"].tolist()
        self.labels = (df["label"].astype(int) - 1).tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoded = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# MODEL
class HubertClassifier(nn.Module):
    def __init__(self, model_name, num_labels=5):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)

        # Freeze everything
        for p in self.encoder.parameters():
            p.requires_grad = False

        # Unfreeze last 2 layers
        for layer in self.encoder.encoder.layer[-8:]:
            for p in layer.parameters():
                p.requires_grad = True

        hidden = self.encoder.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, num_labels),
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_token = out.last_hidden_state[:, 0]
        logits = self.classifier(cls_token)
        return logits

# METRICS
def within_k_accuracy(y_true, y_pred, k=1):
    return float(np.mean(np.abs(y_true - y_pred) <= k))

# EVALUATION CORE
def run_eval(model, loader, device, name):
    model.eval()
    preds, labels = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Evaluating {name}", file=sys.stdout, ascii=True, dynamic_ncols=True):
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            preds.extend(logits.argmax(dim=1).cpu().numpy())
            labels.extend(batch["labels"].cpu().numpy())

    preds = np.array(preds)
    labels = np.array(labels)

    logger.info(f"{name.upper()} CLASSIFICATION REPORT")
    logger.info("\n" + classification_report(labels, preds, digits=4))

    logger.info(f"{name} accuracy: {(preds == labels).mean():.4f}")
    logger.info(f"{name} within-1 accuracy: {within_k_accuracy(labels, preds, 1):.4f}")
    logger.info(f"{name} within-2 accuracy: {within_k_accuracy(labels, preds, 2):.4f}")

    return labels, preds

# PLOTTING
def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[f"P{i}" for i in range(1, 6)],
        yticklabels=[f"T{i}" for i in range(1, 6)],
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(EVAL_DIR / filename, dpi=150)
    plt.close()

def plot_training_curves():
    history_path = MODEL_DIR / "training_history.csv"
    if not history_path.exists():
        logger.warning("training_history.csv not found — skipping curve plotting")
        return

    df = pd.read_csv(history_path)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(df["epoch"], df["train_loss"], label="Train Loss")
    plt.plot(df["epoch"], df["val_loss"], label="Val Loss")
    plt.legend()
    plt.title("Loss Curves")

    plt.subplot(1, 2, 2)
    plt.plot(df["epoch"], df["train_acc"], label="Train Acc")
    plt.plot(df["epoch"], df["val_acc"], label="Val Acc")
    plt.legend()
    plt.title("Accuracy Curves")

    plt.tight_layout()
    plt.savefig(EVAL_DIR / "training_curves.png", dpi=150)
    plt.close()


# MAIN
def main():
    device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = HubertClassifier(MODEL_NAME).to(device)

    state = torch.load(MODEL_DIR / "hubert_classifier.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()

    df_train = pd.read_csv(TRAIN_CSV)
    df_test = pd.read_csv(TEST_CSV)

    from sklearn.model_selection import train_test_split
    _, df_val = train_test_split(
        df_train,
        test_size=0.15,
        stratify=df_train["label"],
        random_state=42,
    )

    val_loader = DataLoader(
        TextDataset(df_val, tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE,
    )

    test_loader = DataLoader(
        TextDataset(df_test, tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE,
    )

    y_val, p_val = run_eval(model, val_loader, device, "Validation")
    y_test, p_test = run_eval(model, test_loader, device, "Test")

    plot_confusion_matrix(
        y_val, p_val,
        "Confusion Matrix - Validation",
        "confusion_matrix_validation.png",
    )

    plot_confusion_matrix(
        y_test, p_test,
        "Confusion Matrix - Test",
        "confusion_matrix_test.png",
    )

    plot_training_curves()

    logger.info("===== Evaluation Completed =====")

if __name__ == "__main__":
    main()
