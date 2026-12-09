import argparse
import json
from pathlib import Path
from sklearn.metrics import cohen_kappa_score

LABELS = [
    "O",
    "GESTE",
    "ORGANE",
    "COMPLICATION",
    "INSTRUMENT",
    "MESURE",
    "ISSUE",
    "BIOMARQUEUR",
]


def extract_spans_by_task(export_path: Path) -> dict[int, list[tuple[int, int, str]]]:
    data = json.loads(export_path.read_text(encoding="utf-8"))
    tasks_spans: dict[int, list[tuple[int, int, str]]] = {}

    for item in data:
        task_id = item.get("id")
        annotations = item.get("annotations", [])
        if not annotations:
            continue
        # Prend la dernière soumission de la tâche
        results = annotations[-1].get("result", [])
        spans = []
        for r in results:
            if r.get("type") == "labels":
                val = r.get("value", {})
                start = val.get("start")
                end = val.get("end")
                labs = val.get("labels", [])
                if start is not None and end is not None and labs:
                    spans.append((int(start), int(end), str(labs[0])))
        tasks_spans[task_id] = spans

    return tasks_spans


def build_char_label_vectors(
    data_a: list[dict],
    spans_a: dict[int, list[tuple[int, int, str]]],
    spans_b: dict[int, list[tuple[int, int, str]]],
) -> tuple[list[str], list[str]]:
    y_a, y_b = [], []

    for item in data_a:
        task_id = item.get("id")
        text = (item.get("data") or {}).get("text", "")
        if not text or task_id not in spans_a or task_id not in spans_b:
            continue

        vec_a = ["O"] * len(text)
        vec_b = ["O"] * len(text)

        for start, end, label in spans_a[task_id]:
            for i in range(max(0, start), min(len(text), end)):
                vec_a[i] = label

        for start, end, label in spans_b[task_id]:
            for i in range(max(0, start), min(len(text), end)):
                vec_b[i] = label

        y_a.extend(vec_a)
        y_b.extend(vec_b)

    return y_a, y_b


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Cohen's Kappa for Label Studio NER exports.")
    parser.add_argument("--ann1", type=Path, required=True, help="Path to annotator 1 JSON export")
    parser.add_argument("--ann2", type=Path, required=True, help="Path to annotator 2 JSON export")
    parser.add_argument("--min-kappa", type=float, default=0.80, help="Target Kappa threshold")
    args = parser.parse_args()

    raw_a = json.loads(args.ann1.read_text(encoding="utf-8"))
    spans_a = extract_spans_by_task(args.ann1)
    spans_b = extract_spans_by_task(args.ann2)

    y_a, y_b = build_char_label_vectors(raw_a, spans_a, spans_b)
    if not y_a:
        raise ValueError("Aucune tâche commune annotée dans les deux fichiers.")

    kappa = cohen_kappa_score(y_a, y_b, labels=LABELS)
    print(f"Cohen's Kappa (caractères): {kappa:.4f} (seuil cible >= {args.min_kappa:.2f})")
    print("STATUT:", "VALIDE (>= seuil)" if kappa >= args.min_kappa else "A REVOIR (< seuil)")


if __name__ == "__main__":
    main()