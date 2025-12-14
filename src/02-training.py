import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from transformers import logging as hf_logging
hf_logging.set_verbosity_error()


import random
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModel,
    AdamW,
    get_linear_schedule_with_warmup,
)

from src.config import (
    TRAIN_CSV,
    MAX_LEN,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    MODEL_NAME,
    MODEL_DIR,
    LOG_DIR,
)
from src.utils import setup_logger


# LOGGING & REPRODUCIBILITY
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = setup_logger(
    name="trainer",
    log_file=LOG_DIR / "run.log",
)

logger.info("===== [TRAINING] Script Started =====")


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(torch.get_num_threads())
torch.set_float32_matmul_precision("high")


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

        self.class_weights = None

    def ordinal_penalty(self, logits, labels):
        preds = torch.argmax(logits, dim=1)
        return torch.mean((preds.float() - labels.float()).abs())

    def forward(self, input_ids, attention_mask, labels=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_token = out.last_hidden_state[:, 0]
        logits = self.classifier(cls_token)

        loss = None
        if labels is not None:
            ce_loss = nn.CrossEntropyLoss(weight=self.class_weights, label_smoothing=0.1)(logits, labels)
            ord_loss = self.ordinal_penalty(logits, labels)
            loss = ce_loss + 0.3 * ord_loss

        return loss, logits


# UTILITIES
def count_parameters(model: nn.Module) -> Tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return trainable, frozen

def evaluate(model, loader, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for batch in loader:
            loss, logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["labels"].to(device),
            )
            total_loss += loss.item() * batch["labels"].size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == batch["labels"].to(device)).sum().item()
            total += batch["labels"].size(0)

    return total_loss / total, correct / total


# TRAIN
def train():
    logger.info(
        f"Hyperparameters | epochs={EPOCHS}, batch_size={BATCH_SIZE}, "
        f"max_len={MAX_LEN}, base_lr={LEARNING_RATE}"
    )

    df = pd.read_csv(TRAIN_CSV)
    logger.info(f"Loaded {len(df)} samples")
    logger.info(f"Label distribution:\n{df['label'].value_counts().sort_index()}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    from sklearn.model_selection import train_test_split
    df_train, df_val = train_test_split(
        df,
        test_size=0.15,
        stratify=df["label"],
        random_state=SEED,
    )

    train_loader = DataLoader(
        TextDataset(df_train, tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TextDataset(df_val, tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE,
    )

    counts = df_train["label"].value_counts().sort_index()
    weights = (counts.sum() / (5 * counts)).values
    weights = torch.tensor(weights, dtype=torch.float32)

    device = torch.device("cpu")
    model = HubertClassifier(MODEL_NAME).to(device)
    model.class_weights = weights.to(device)

    trainable, frozen = count_parameters(model)
    logger.info(
        f"Model parameters | trainable={trainable:,}, frozen={frozen:,}, "
        f"total={trainable + frozen:,}"
    )

    optimizer = AdamW(
        [
            {"params": model.encoder.parameters(), "lr": LEARNING_RATE * 0.2},
            {"params": model.classifier.parameters(), "lr": LEARNING_RATE},
        ],
        weight_decay=0.01,
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * len(train_loader) * EPOCHS),
        num_training_steps=len(train_loader) * EPOCHS,
    )

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = -1.0
    patience = 2
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        logger.info(f"===== Epoch {epoch}/{EPOCHS} =====")
        model.train()

        correct, total, loss_sum = 0, 0, 0.0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{EPOCHS}",
            ascii=True,
            dynamic_ncols=True,
        )

        for batch in progress:
            optimizer.zero_grad()

            loss, logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["labels"].to(device),
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            loss_sum += loss.item() * batch["labels"].size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == batch["labels"].to(device)).sum().item()
            total += batch["labels"].size(0)

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{correct / max(total, 1):.4f}",
            )

        train_loss = loss_sum / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, device)

        logger.info(f"Epoch {epoch} train | loss={train_loss:.4f}, acc={train_acc:.4f}")
        logger.info(f"Epoch {epoch} valid | loss={val_loss:.4f}, acc={val_acc:.4f}")

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), MODEL_DIR / "hubert_classifier.pt")
            logger.info("Best model saved (by val_acc).")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info("Early stopping triggered.")
                break

    pd.DataFrame(history).to_csv(MODEL_DIR / "training_history.csv", index=False)
    logger.info("Training history saved.")


# ENTRY POINT
if __name__ == "__main__":
    train()
