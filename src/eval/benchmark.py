from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.graph.build_graph import build_patient_graph
from src.models.multitask_risk import (
    evaluate_multitask_predictions,
    extract_graph_feature_vector,
    predict_multitask_risk,
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, x))))


def baseline_entity_count_risk(graph_dict: dict[str, Any]) -> dict[str, float]:
    """Baseline simple basée uniquement sur la densité d'entités/complications."""
    nodes = list(graph_dict.get("nodes", []))
    n_comp = sum(1 for n in nodes if n.get("label") == "COMPLICATION")
    n_total = len(nodes)
    comp_p = round(_sigmoid(-1.5 + 1.4 * n_comp + 0.08 * n_total), 4)
    conv_p = round(_sigmoid(-1.8 + 0.9 * n_comp + 0.05 * n_total), 4)
    rec_p = round(_sigmoid(-1.6 + 0.7 * n_comp + 0.06 * n_total), 4)
    return {
        "complication_prob": comp_p,
        "conversion_prob": conv_p,
        "recurrence_risk": rec_p,
    }


FEATURE_NAMES = [
    "geste_count",
    "organe_count",
    "complication_count",
    "instrument_count",
    "mesure_count",
    "issue_count",
    "biomarker_count",
    "edge_density",
    "risk_edges",
    "duration_norm",
    "blood_loss_norm",
    "psa_norm",
    "has_conversion",
    "favorable_issue",
]


def feature_ablation_importance(graph_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """Mesure l'impact de chaque feature en la mettant à 0 (ablation locale)."""
    base = predict_multitask_risk(graph_dict)
    base_feats = extract_graph_feature_vector(graph_dict)
    impacts: list[dict[str, Any]] = []

    for idx, fname in enumerate(FEATURE_NAMES):
        ablated_feats = list(base_feats)
        ablated_feats[idx] = 0.0
        comp_raw = -1.7 + 2.4 * ablated_feats[2] + 1.1 * ablated_feats[8] + 0.9 * ablated_feats[10] + 0.6 * ablated_feats[9] - 0.8 * ablated_feats[13]
        conv_raw = -2.2 + 2.8 * ablated_feats[12] + 1.2 * ablated_feats[2] + 0.9 * ablated_feats[9] + 0.8 * ablated_feats[10]
        rec_raw = -1.6 + 1.6 * ablated_feats[11] + 1.2 * ablated_feats[6] + 1.1 * ablated_feats[2] + 0.8 * ablated_feats[12] - 0.5 * ablated_feats[13]

        delta = round(
            abs(base.complication_prob - _sigmoid(comp_raw))
            + abs(base.conversion_prob - _sigmoid(conv_raw))
            + abs(base.recurrence_risk - _sigmoid(rec_raw)),
            4,
        )
        impacts.append({"feature": fname, "ablation_delta": delta})

    impacts.sort(key=lambda x: x["ablation_delta"], reverse=True)
    return impacts


@dataclass
class BenchmarkReport:
    num_samples: int
    multitask_metrics: dict[str, dict[str, float | None]]
    baseline_metrics: dict[str, dict[str, float | None]]
    top_ablation_features: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_benchmark() -> BenchmarkReport:
    samples = [
        {
            "language": "fr",
            "text": "Néphrectomie partielle du rein droit par robot da Vinci, durée opératoire 110 min, pertes sanguines 180 mL, suites simples.",
            "entities": [
                {"label": "GESTE", "text": "Néphrectomie partielle", "start": 0, "end": 22, "confidence": 0.97},
                {"label": "ORGANE", "text": "rein droit", "start": 26, "end": 36, "confidence": 0.96},
                {"label": "INSTRUMENT", "text": "robot da Vinci", "start": 41, "end": 55, "confidence": 0.95},
                {"label": "MESURE", "text": "110 min", "start": 75, "end": 82, "confidence": 0.98},
                {"label": "MESURE", "text": "180 mL", "start": 102, "end": 108, "confidence": 0.98},
                {"label": "ISSUE", "text": "suites simples", "start": 110, "end": 124, "confidence": 0.93},
            ],
            "y": {"complication_prob": 0, "conversion_prob": 0, "recurrence_risk": 0},
        },
        {
            "language": "fr",
            "text": "Prostatectomie radicale, PSA 18 ng/mL, durée opératoire 210 min, pertes sanguines 650 mL, hémorragie peropératoire.",
            "entities": [
                {"label": "GESTE", "text": "Prostatectomie radicale", "start": 0, "end": 23, "confidence": 0.96},
                {"label": "BIOMARQUEUR", "text": "PSA", "start": 25, "end": 28, "confidence": 0.95},
                {"label": "MESURE", "text": "18 ng/mL", "start": 29, "end": 37, "confidence": 0.98},
                {"label": "MESURE", "text": "210 min", "start": 57, "end": 64, "confidence": 0.97},
                {"label": "MESURE", "text": "650 mL", "start": 84, "end": 90, "confidence": 0.98},
                {"label": "COMPLICATION", "text": "hémorragie peropératoire", "start": 92, "end": 117, "confidence": 0.96},
            ],
            "y": {"complication_prob": 1, "conversion_prob": 0, "recurrence_risk": 1},
        },
        {
            "language": "en",
            "text": "Laparoscopic partial nephrectomy, operative time 195 min, blood loss 550 mL, conversion to open surgery.",
            "entities": [
                {"label": "GESTE", "text": "partial nephrectomy", "start": 13, "end": 32, "confidence": 0.95},
                {"label": "MESURE", "text": "195 min", "start": 49, "end": 56, "confidence": 0.97},
                {"label": "MESURE", "text": "550 mL", "start": 70, "end": 76, "confidence": 0.97},
                {"label": "ISSUE", "text": "conversion to open surgery", "start": 78, "end": 104, "confidence": 0.96},
            ],
            "y": {"complication_prob": 1, "conversion_prob": 1, "recurrence_risk": 0},
        },
        {
            "language": "fr",
            "text": "Résection transurétrale de vessie, durée opératoire 55 min, pertes sanguines 80 mL, suites simples.",
            "entities": [
                {"label": "GESTE", "text": "Résection transurétrale", "start": 0, "end": 23, "confidence": 0.95},
                {"label": "ORGANE", "text": "vessie", "start": 27, "end": 33, "confidence": 0.96},
                {"label": "MESURE", "text": "55 min", "start": 53, "end": 59, "confidence": 0.97},
                {"label": "MESURE", "text": "80 mL", "start": 79, "end": 84, "confidence": 0.97},
                {"label": "ISSUE", "text": "suites simples", "start": 86, "end": 100, "confidence": 0.92},
            ],
            "y": {"complication_prob": 0, "conversion_prob": 0, "recurrence_risk": 0},
        },
    ]

    tasks = ("complication_prob", "conversion_prob", "recurrence_risk")
    y_true = {t: [s["y"][t] for s in samples] for t in tasks}
    y_pred_model = {t: [] for t in tasks}
    y_pred_base = {t: [] for t in tasks}

    last_graph: dict[str, Any] = {}
    for s in samples:
        g = build_patient_graph(s, source_text=s["text"]).to_dict()
        last_graph = g
        pred = predict_multitask_risk(g).to_dict()
        base = baseline_entity_count_risk(g)
        for t in tasks:
            y_pred_model[t].append(pred[t])
            y_pred_base[t].append(base[t])

    report = BenchmarkReport(
        num_samples=len(samples),
        multitask_metrics=evaluate_multitask_predictions(y_true, y_pred_model),
        baseline_metrics=evaluate_multitask_predictions(y_true, y_pred_base),
        top_ablation_features=feature_ablation_importance(last_graph)[:5],
    )
    out_path = Path("data/processed/benchmark_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_benchmark()
    print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
