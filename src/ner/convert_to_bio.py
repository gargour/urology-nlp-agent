import argparse
import json
import re
from pathlib import Path


def tokenize_with_spans(text: str):
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text)]


def spans_to_bio(text: str, entities: list[tuple[int, int, str]]):
    tokens = tokenize_with_spans(text)
    tags = ["O"] * len(tokens)

    # Trier par début puis longueur décroissante
    sorted_ents = sorted(entities, key=lambda x: (x[0], -(x[1] - x[0])))

    for start, end, label in sorted_ents:
        matched_indices = [
            i for i, (_, t_start, t_end) in enumerate(tokens)
            if not (t_end <= start or t_start >= end)
        ]
        if not matched_indices:
            continue
        first = True
        for idx in matched_indices:
            if tags[idx] == "O":
                prefix = "B" if first else "I"
                tags[idx] = f"{prefix}-{label}"
                first = False

    return [t[0] for t in tokens], tags


def convert_file(json_path: Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    samples = []

    for task in data:
        text = (
            task.get("data", {}).get("text")
            or task.get("data", {}).get("report")
            or ""
        )
        annotations = task.get("annotations", [])
        if not text or not annotations:
            continue

        last_ann = annotations[-1]
        entities = []
        for item in last_ann.get("result", []):
            if item.get("type") == "labels":
                val = item.get("value", {})
                start = val.get("start")
                end = val.get("end")
                labels = val.get("labels", [])
                if start is not None and end is not None and labels:
                    entities.append((int(start), int(end), labels[0]))

        tokens, tags = spans_to_bio(text, entities)
        samples.append({
            "id": task.get("id"),
            "report_id": task.get("data", {}).get("report_id", ""),
            "tokens": tokens,
            "ner_tags": tags,
        })

    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Chemin vers export Label Studio JSON")
    parser.add_argument("--output", required=True, help="Chemin de sortie JSONL")
    args = parser.parse_args()

    samples = convert_file(Path(args.input))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"Converti {len(samples)} rapports -> {out_path}")
    for s in samples:
        non_o = [(tok, tag) for tok, tag in zip(s["tokens"], s["ner_tags"]) if tag != "O"]
        print(f"  [{s['report_id'] or s['id']}] entités BIO: {non_o}")


if __name__ == "__main__":
    main()