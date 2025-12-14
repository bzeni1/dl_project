import warnings
warnings.filterwarnings("ignore")

from transformers import logging as hf_logging
hf_logging.set_verbosity_error()

from typing import List, Dict
import torch
import torch.nn as nn
import numpy as np
from transformers import AutoTokenizer, AutoModel

from src.config import (
    MODEL_NAME,
    MODEL_DIR,
    MAX_LEN,
    LOG_DIR,
)
from src.utils import setup_logger

LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = setup_logger(
    name="inference",
    log_file=LOG_DIR / "run.log",
)

logger.info("===== [INFERENCE] Started =====")

EXAMPLES: List[Dict] = [
    {
        "text": "A megrendelés elküldése írásbeli, rögzített szerződésnek tekinthető, mely a megrendelő és a Cég között magyar nyelven jött létre",
        "expected": 5,
    },
    {
        "text": "Bármely módosítás abban az időpontban lép hatályba, amikor az online megtalálható a Cég weboldalán és a webshopban",
        "expected": 4,
    },
    {
        "text": "Nem használhatja a Szolgáltatásokat, amennyiben: (a) nem köthet velünk kötelező érvényű szerződést; vagy (b) a jelen Feltételek megsértése miatt vagy más észszerű okból eltiltjuk Önt a Szolgáltatások használatától",
        "expected": 3,
    },
    {
        "text": "Az Ügyfél jelen ÁFF elfogadását követően a Megrendelés gombra kattintva véglegesítheti a Megrendelést",
        "expected": 5,
    },
    {
        "text": "A megrendelés elektronikus úton megkötött szerződésnek minősül, amelyre a Polgári Törvénykönyvről szóló 2013. évi V. törvény, az Elektronikus Kereskedelmi Szolgáltatások, valamint az információs társadalommal összefüggő szolgáltatások egyes kérdéseiről szóló évi CVIII. törvényben foglaltak irányadók",
        "expected": 1,
    },
    {
        "text": "Kizárólag a Szolgáltatások nyújtására vonatkozó szerződéses kötelezettségünk tekintetében vagyunk felelősek Önnel szemben. Semmilyen esetben sem vállalunk felelősséget harmadik felek semmilyen cselekedetéért vagy mulasztásáért.",
        "expected": 3,
    },
    {
        "text": "Az Ügyfél felel a Saját fiókjába történő belépésért, annak adott esetben történő automatikussá tételéért és a belépéshez szükséges jelszó meghatározásáért, megadásáért, valamint annak harmadik személy részére történő esetleges továbbításáért, hozzáférhetővé tételéért.",
        "expected": 2,
    },
    {
        "text": "A weboldalon 18. életévét betöltött természetes személy vásárolhat. A vevő a megrendelő e-mail elküldésével elfogadja a Szolgáltatásra vonatkozó szerződés feltételeit.",
        "expected": 5,
    },
    {
        "text": "A felek a szerződés Ptk. 6:278. § (1) bekezdése szerinti felmondás jogát akként korlátozzák, hogy a szerződés kizárólag az alábbi 10.3.-10.7. pontok szerint szüntethető meg felmondással.",
        "expected": 1,
    },
    {
        "text": "Megbízott gondoskodik az adatok biztonságáról, így különösen a jogosulatlan hozzáférés, megváltoztatás és nyilvánosságra hozás elkerüléséről.",
        "expected": 3,
    },
]

# MODEL
class HubertClassifier(nn.Module):
    def __init__(self, model_name, num_labels=5):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)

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
        return self.classifier(cls_token)

# INFERENCE ENGINE
class ReadabilityInference:
    def __init__(self):
        self.device = torch.device("cpu")

        logger.info(f"Device: {self.device}")
        logger.info(f"Loading tokenizer: {MODEL_NAME}")

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        logger.info("Loading model architecture")
        self.model = HubertClassifier(MODEL_NAME).to(self.device)

        model_path = MODEL_DIR / "hubert_classifier.pt"
        logger.info(f"Loading weights from: {model_path}")

        state = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()

        logger.info("Model loaded successfully")

    def predict(self, texts: List[str]) -> List[np.ndarray]:
        results = []

        for text in texts:
            encoding = self.tokenizer(
                text,
                max_length=MAX_LEN,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)

            with torch.no_grad():
                logits = self.model(input_ids, attention_mask)
                probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

            results.append(probs)

        return results


# OUTPUT LOGGING
def log_results(examples: List[Dict], probabilities: List[np.ndarray]) -> None:
    predictions = []
    confidences = []

    for idx, (ex, probs) in enumerate(zip(examples, probabilities)):
        predicted = int(np.argmax(probs)) + 1
        confidence = float(np.max(probs))

        predictions.append(predicted)
        confidences.append(confidence)

        logger.info("")
        logger.info("[Text %d]", idx + 1)
        logger.info("Expected: %d", ex["expected"])
        logger.info("Predicted: %d", predicted)

        prob_str = " | ".join(
            [f"L{i+1}: {p*100:.1f}%" for i, p in enumerate(probs)]
        )
        logger.info("Probabilities: %s", prob_str)

    
    # SUMMARY
    logger.info("")
    logger.info("SUMMARY")

    total = len(predictions)
    avg_conf = sum(confidences) / total if total > 0 else 0.0

    logger.info("Total texts: %d", total)
    logger.info("Average confidence: %.2f%%", avg_conf * 100)

    logger.info("")
    logger.info("Label distribution:")

    for label in range(1, 6):
        count = predictions.count(label)
        pct = (count / total * 100) if total > 0 else 0.0
        logger.info("  Label %d: %d (%.1f%%)", label, count, pct)

    logger.info("")
    logger.info("INFERENCE COMPLETE")



# ENTRY POINT
def main():
    texts = [e["text"] for e in EXAMPLES]

    engine = ReadabilityInference()
    probabilities = engine.predict(texts)

    log_results(EXAMPLES, probabilities)

if __name__ == "__main__":
    main()
