import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parent))
from postprocess import clean_span

ENTITY_TYPES = [
    "GESTE",
    "ORGANE",
    "COMPLICATION",
    "INSTRUMENT",
    "MESURE",
    "ISSUE",
    "BIOMARQUEUR",
]

_MODEL_CACHE: dict[str, tuple[AutoTokenizer, AutoModelForTokenClassification]] = {}


def get_model_and_tokenizer(model_dir: str):
    if model_dir not in _MODEL_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForTokenClassification.from_pretrained(model_dir)
        model.eval()
        _MODEL_CACHE[model_dir] = (tokenizer, model)
    return _MODEL_CACHE[model_dir]


def tokenize_with_spans(text: str):
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text)]


def detect_lang_simple(text: str) -> str:
    fr_markers = (" le ", " la ", " les ", " des ", " du ", " avec ", " sous ", " à ", " opératoire", " rénal")
    low = f" {text.lower()} "
    return "fr" if sum(1 for m in fr_markers if m in low) >= 2 else "en"


def predict_entities(
    text: str,
    model_dir: str = "models/ner-v5",
    min_confidence: float = 0.0,
    lang: str | None = None,
) -> list[dict]:
    tokenizer, model = get_model_and_tokenizer(model_dir)
    detected_lang = lang or detect_lang_simple(text)

    words_spans = tokenize_with_spans(text)
    if not words_spans:
        return []

    words = [w for w, _, _ in words_spans]
    encoded = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    with torch.no_grad():
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[0]
        pred_ids = torch.argmax(probs, dim=-1).tolist()
        max_probs = torch.max(probs, dim=-1).values.tolist()

    word_ids = encoded.word_ids(batch_index=0)
    word_preds = {}
    for token_idx, word_idx in enumerate(word_ids):
        if word_idx is not None and word_idx not in word_preds:
            label = model.config.id2label[pred_ids[token_idx]]
            score = round(float(max_probs[token_idx]), 3)
            word_preds[word_idx] = (label, score)

    raw_entities = []
    current = None

    for idx, (word, start, end) in enumerate(words_spans):
        label, score = word_preds.get(idx, ("O", 0.0))
        if label == "O":
            if current:
                raw_entities.append(current)
                current = None
            continue

        prefix, ent_type = label.split("-", 1)
        if prefix == "B" or current is None or current["label"] != ent_type:
            if current:
                raw_entities.append(current)
            current = {
                "label": ent_type,
                "start": start,
                "end": end,
                "scores": [score],
            }
        else:
            current["end"] = end
            current["scores"].append(score)

    if current:
        raw_entities.append(current)

    entities = []
    for ent in raw_entities:
        scores = ent.pop("scores", [])
        conf = round(sum(scores) / len(scores), 3) if scores else 0.0
        if conf < min_confidence:
            continue
        cleaned = clean_span(text, ent["start"], ent["end"], ent["label"], lang=detected_lang)
        if cleaned:
            entities.append({
                "label": cleaned["entity"],
                "text": cleaned["text"],
                "start": cleaned["start"],
                "end": cleaned["end"],
                "confidence": conf,
            })

    return entities


def group_entities(entities: list[dict]) -> dict[str, list[str]]:
    grouped = {etype: [] for etype in ENTITY_TYPES}
    for ent in entities:
        lbl = ent["label"]
        if lbl in grouped and ent["text"] not in grouped[lbl]:
            grouped[lbl].append(ent["text"])
    return grouped


def extract_report(
    text: str,
    model_dir: str = "models/ner-v5",
    min_confidence: float = 0.0,
    lang: str | None = None,
) -> dict:
    detected_lang = lang or detect_lang_simple(text)
    entities = predict_entities(text, model_dir=model_dir, min_confidence=min_confidence, lang=detected_lang)
    return {
        "language": detected_lang,
        "entities": entities,
        "grouped": group_entities(entities),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/ner-v5")
    parser.add_argument(
        "--text",
        default="Néphrectomie élargie du rein droit sous cœlioscopie, durée opératoire 95 min, saignement estimé à 150 mL, sans complication peropératoire.",
    )
    parser.add_argument("--min-conf", type=float, default=0.0)
    args = parser.parse_args()

    result = extract_report(args.text, model_dir=args.model_dir, min_confidence=args.min_conf)
    print(f"Langue : {result['language']}")
    print(f"Texte  : {args.text}\n")
    if not result["entities"]:
        print("Aucune entité extraite.")
    for e in result["entities"]:
        print(f"  - [{e['label']}] '{e['text']}' ({e['start']}:{e['end']}) conf={e['confidence']}")

    print("\nJSON groupé :")
    print(json.dumps(result["grouped"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()