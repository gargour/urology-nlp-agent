from __future__ import annotations

from src.agent.synthesize import synthesize_operative_report
from src.eval.benchmark import run_benchmark
from src.graph.build_graph import build_patient_graph
from src.models.multitask_risk import predict_multitask_risk
from src.rag.guidelines_kb import UrologyGuidelinesRAG
from src.risk.score_otrs import compute_otrs


SAMPLE_NER = {
    "language": "fr",
    "text": "Néphrectomie partielle du rein droit par robot da Vinci, durée opératoire 110 min, pertes sanguines 180 mL, créatinine postopératoire 12 mg/L, suites simples.",
    "entities": [
        {"label": "GESTE", "text": "Néphrectomie partielle", "start": 0, "end": 22, "confidence": 0.97},
        {"label": "ORGANE", "text": "rein droit", "start": 26, "end": 36, "confidence": 0.96},
        {"label": "INSTRUMENT", "text": "robot da Vinci", "start": 41, "end": 55, "confidence": 0.95},
        {"label": "MESURE", "text": "110 min", "start": 75, "end": 82, "confidence": 0.98},
        {"label": "MESURE", "text": "180 mL", "start": 102, "end": 108, "confidence": 0.98},
        {"label": "BIOMARQUEUR", "text": "créatinine postopératoire", "start": 110, "end": 137, "confidence": 0.94},
        {"label": "MESURE", "text": "12 mg/L", "start": 138, "end": 145, "confidence": 0.97},
        {"label": "ISSUE", "text": "suites simples", "start": 147, "end": 161, "confidence": 0.92},
    ],
}


def test_graph_and_otrs() -> None:
    graph = build_patient_graph(SAMPLE_NER, source_text=SAMPLE_NER["text"]).to_dict()
    assert graph["metadata"]["num_nodes"] == 8
    assert graph["metadata"]["num_edges"] > 0

    otrs = compute_otrs(graph).to_dict()
    assert 0.0 <= otrs["score_otrs"] <= 1.0
    assert otrs["risk_level"] in {"LOW", "MODERATE", "HIGH"}


def test_multitask_prediction_bounds() -> None:
    graph = build_patient_graph(SAMPLE_NER, source_text=SAMPLE_NER["text"]).to_dict()
    pred = predict_multitask_risk(graph).to_dict()
    for key in ("complication_prob", "conversion_prob", "recurrence_risk"):
        assert 0.0 <= pred[key] <= 1.0


def test_rag_and_synthesis_factuality() -> None:
    rag = UrologyGuidelinesRAG()
    hits = rag.retrieve("néphrectomie partielle rein créatinine", top_k=2)
    assert len(hits) >= 1

    report = synthesize_operative_report(
        text=SAMPLE_NER["text"],
        ner_result=SAMPLE_NER,
        rag_engine=rag,
    )
    assert report.factuality_check["factuality_score"] == 1.0
    assert len(report.retrieved_guidelines) >= 1
    assert "## Synthèse Opératoire" in report.to_markdown()


def test_benchmark_runner() -> None:
    bench = run_benchmark()
    assert bench.num_samples == 4
    assert "complication_prob" in bench.multitask_metrics
    assert "brier_score" in bench.multitask_metrics["complication_prob"]
