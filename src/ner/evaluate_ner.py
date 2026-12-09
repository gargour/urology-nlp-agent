import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.metrics.sequence_labeling import get_entities
from transformers import AutoModelForTokenClassification, AutoTokenizer


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def entity_distribution(rows: list[dict]) -> Counter:
    counts = Counter()
    for row in rows:
        for tag in row.get("ner_tags", []):
            if tag.startswith("B-"):
                counts[tag[2:]] += 1
    return counts


def split_dataset(input_path: Path, train_path: Path, val_path: Path, val_ratio: float, seed: int):
    rows = load_jsonl(input_path)
    if len(rows) < 2:
        raise ValueError("Il faut au moins 2 rapports pour créer un split train/val.")

    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)

    val_size = max(1, int(round(len(shuffled) * val_ratio)))
    val_rows = shuffled[:val_size]
    train_rows = shuffled[val_size:]

    save_jsonl(train_rows, train_path)
    save_jsonl(val_rows, val_path)

    print(f"Split effectué ({len(rows)} rapports total) :")
    print(f"  Train ({len(train_rows)}) -> {train_path} | Entités : {dict(entity_distribution(train_rows))}")
    print(f"  Val   ({len(val_rows)}) -> {val_path} | Entités : {dict(entity_distribution(val_rows))}")


def evaluate_model(data_path: Path, model_dir: str, show_errors: bool = False):
    rows = load_jsonl(data_path)
    if not rows:
        raise ValueError(f"Aucune donnée dans {data_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    model.eval()

    y_true = []
    y_pred = []

    for row in rows:
        tokens = row["tokens"]
        gold_tags = row["ner_tags"]

        encoded = tokenizer(
            tokens,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
        )

        with torch.no_grad():
            logits = model(**encoded).logits
            pred_ids = torch.argmax(logits, dim=-1)[0].tolist()

        word_ids = encoded.word_ids(batch_index=0)
        word_preds = {}
        for token_idx, word_idx in enumerate(word_ids):
            if word_idx is not None and word_idx not in word_preds:
                word_preds[word_idx] = model.config.id2label[pred_ids[token_idx]]

        pred_tags = [word_preds.get(i, "O") for i in range(len(tokens))]
        y_true.append(gold_tags)
        y_pred.append(pred_tags)

        if show_errors:
            gold_ents = set(get_entities(gold_tags))
            pred_ents = set(get_entities(pred_tags))
            missed = sorted(gold_ents - pred_ents)
            false_pos = sorted(pred_ents - gold_ents)
            if missed or false_pos:
                print(f"\n[{row.get('report_id', row.get('id'))}]")
                for label, s, e in missed:
                    print(f"  - MANQUÉ (FN) [{label}] : {' '.join(tokens[s:e+1])}")
                for label, s, e in false_pos:
                    print(f"  + FAUX   (FP) [{label}] : {' '.join(tokens[s:e+1])}")

    print("\n=== Résultats globaux (seqeval - niveau entité) ===")
    print(f"Précision : {precision_score(y_true, y_pred):.4f}")
    print(f"Rappel    : {recall_score(y_true, y_pred):.4f}")
    print(f"F1-score  : {f1_score(y_true, y_pred):.4f}")
    print("\n=== Rapport détaillé par entité ===")
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["split", "eval"], required=True)
    parser.add_argument("--data", default="data/processed/ner_bio.jsonl")
    parser.add_argument("--train-out", default="data/processed/train.jsonl")
    parser.add_argument("--val-out", default="data/processed/val.jsonl")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-dir", default="models/ner-v2")
    parser.add_argument("--errors", action="store_true")
    args = parser.parse_args()

    if args.mode == "split":
        split_dataset(
            Path(args.data),
            Path(args.train_out),
            Path(args.val_out),
            args.val_ratio,
            args.seed,
        )
    elif args.mode == "eval":
        evaluate_model(Path(args.data), args.model_dir, show_errors=args.errors)


if __name__ == "__main__":
    main()