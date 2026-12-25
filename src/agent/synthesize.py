from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.graph.build_graph import build_patient_graph
from src.rag.guidelines_kb import UrologyGuidelinesRAG, check_entity_factuality
from src.risk.score_otrs import compute_otrs


@dataclass
class ClinicalDecisionSupportReport:
    language: str
    otrs_score: float
    risk_level: str
    operative_summary: dict[str, list[str]]
    clinical_highlights: list[str]
    decision_support_recommendations: list[str]
    graph_summary: dict[str, Any] = field(default_factory=dict)
    retrieved_guidelines: list[dict[str, Any]] = field(default_factory=list)
    factuality_check: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            "## Synthèse Opératoire & Aide à la Décision Clinique",
            f"- **Score OTRS :** `{self.otrs_score:.4f}` (**{self.risk_level}**)",
            f"- **Langue détectée :** `{self.language}`",
        ]
        if self.factuality_check:
            f_score = self.factuality_check.get("factuality_score", 1.0)
            lines.append(f"- **Ancrage entités (factualité) :** `{f_score:.2%}`")

        lines.extend(["", "### Entités Clés Extraites"])
        for label, items in self.operative_summary.items():
            val_str = ", ".join(items) if items else "Non mentionné"
            lines.append(f"- **{label}** : {val_str}")

        lines.extend(["", "### Points d'Attention Cliniques"])
        for h in self.clinical_highlights:
            lines.append(f"- {h}")

        lines.extend(["", "### Recommandations d'Aide à la Décision"])
        for rec in self.decision_support_recommendations:
            lines.append(f"- {rec}")

        if self.retrieved_guidelines:
            lines.extend(["", "### Repères Guidelines (EAU / HAS)"])
            for g in self.retrieved_guidelines:
                src = g.get("source", "EAU / HAS")
                txt = g.get("text", "")
                lines.append(f"- **{src}** : {txt}")

        return "\n".join(lines)


def _dedup_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        cleaned = v.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            out.append(cleaned)
    return out


def synthesize_operative_report(
    text: str,
    ner_result: dict[str, Any],
    graph_dict: dict[str, Any] | None = None,
    otrs_dict: dict[str, Any] | None = None,
    rag_engine: UrologyGuidelinesRAG | None = None,
) -> ClinicalDecisionSupportReport:
    """Construit une synthèse structurée, un ancrage RAG EAU/HAS et un contrôle de factualité."""
    if graph_dict is None:
        graph_obj = build_patient_graph(ner_result, source_text=text)
        graph_dict = graph_obj.to_dict()

    if otrs_dict is None:
        otrs_obj = compute_otrs(graph_dict)
        otrs_dict = otrs_obj.to_dict()

    entities: list[dict[str, Any]] = list(ner_result.get("entities", []))
    categories = [
        "GESTE",
        "ORGANE",
        "INSTRUMENT",
        "MESURE",
        "BIOMARQUEUR",
        "COMPLICATION",
        "ISSUE",
    ]
    grouped: dict[str, list[str]] = {cat: [] for cat in categories}
    for ent in entities:
        lbl = str(ent.get("label", ""))
        txt = str(ent.get("text", ""))
        if lbl in grouped:
            grouped[lbl].append(txt)
    for cat in categories:
        grouped[cat] = _dedup_preserve_order(grouped[cat])

    otrs_score = float(otrs_dict.get("score_otrs", 0.0))
    risk_level = str(otrs_dict.get("risk_level", "LOW"))
    factors: list[str] = list(otrs_dict.get("contributing_factors", []))

    recommendations: list[str] = []
    if risk_level == "HIGH":
        recommendations.append(
            "Surveillance post-opératoire renforcée (hémodynamique, diurèse, NFS/créatinine rapprochées) et discussion pluridisciplinaire."
        )
        recommendations.append(
            "Vérifier l'imagerie ou le bilan biologique ciblé selon les complications/mesures signalées."
        )
    elif risk_level == "MODERATE":
        recommendations.append(
            "Suivi post-opératoire standard avec vigilance ciblée sur les paramètres opératoires ou biologiques relevés."
        )
    else:
        recommendations.append(
            "Protocole post-opératoire standard adapté au geste urologique réalisé, sous réserve de validation clinique."
        )

    if grouped["BIOMARQUEUR"]:
        recommendations.append(
            f"Assurer le suivi évolutif des biomarqueurs mentionnés ({', '.join(grouped['BIOMARQUEUR'])}) selon les protocoles du service (références EAU / HAS)."
        )

    recommendations.append(
        "Outil d'aide à la décision : toute conclusion clinique doit être validée par le chirurgien urologue référent."
    )

    rag = rag_engine or UrologyGuidelinesRAG()
    query_parts = [
        *grouped["GESTE"],
        *grouped["ORGANE"],
        *grouped["BIOMARQUEUR"],
        *grouped["COMPLICATION"],
        *factors[:2],
        text[:240],
    ]
    rag_hits = [g.to_dict() for g in rag.retrieve(" ".join(query_parts), top_k=2)]
    fact_check = check_entity_factuality(source_text=text, entities=entities)

    return ClinicalDecisionSupportReport(
        language=str(ner_result.get("language", graph_dict.get("language", "unknown"))),
        otrs_score=otrs_score,
        risk_level=risk_level,
        operative_summary=grouped,
        clinical_highlights=factors,
        decision_support_recommendations=recommendations,
        graph_summary=graph_dict.get("metadata", {}),
        retrieved_guidelines=rag_hits,
        factuality_check=fact_check,
    )


if __name__ == "__main__":
    sample_text = (
        "Néphrectomie partielle du rein droit par robot da Vinci, durée opératoire 110 min, "
        "pertes sanguines 180 mL, créatinine postopératoire 12 mg/L, suites simples."
    )
    graph_path = Path("data/processed/sample_patient_graph.json")
    otrs_path = Path("data/processed/sample_otrs_result.json")

    if not graph_path.exists() or not otrs_path.exists():
        raise FileNotFoundError(
            "Lance d'abord : python -m src.graph.build_graph puis python -m src.risk.score_otrs"
        )

    graph_data = json.loads(graph_path.read_text(encoding="utf-8"))
    otrs_data = json.loads(otrs_path.read_text(encoding="utf-8"))

    try:
        from src.ner.predict_ner import extract_report

        ner_data = extract_report(text=sample_text, model_dir="models/ner-v5", min_confidence=0.3)
        ner_data["text"] = sample_text
    except Exception:
        ner_data = {
            "language": graph_data.get("language", "fr"),
            "text": sample_text,
            "entities": [
                {
                    "label": n["label"],
                    "text": n["text"],
                    "start": n["start"],
                    "end": n["end"],
                    "confidence": n["confidence"],
                }
                for n in graph_data.get("nodes", [])
            ],
        }

    report = synthesize_operative_report(
        text=sample_text,
        ner_result=ner_data,
        graph_dict=graph_data,
        otrs_dict=otrs_data,
    )

    out_md = Path("data/processed/sample_clinical_synthesis.md")
    out_json = Path("data/processed/sample_clinical_synthesis.json")
    out_md.write_text(report.to_markdown(), encoding="utf-8")
    out_json.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    print(report.to_markdown())
    print(f"\nFichiers générés : {out_md} et {out_json}")
