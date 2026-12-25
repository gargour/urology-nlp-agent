from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.synthesize import synthesize_operative_report
from src.graph.build_graph import build_patient_graph
from src.risk.score_otrs import compute_otrs

MODEL_DIR = os.getenv("NER_MODEL_DIR", "models/ner-v5")


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=5, description="Compte-rendu opératoire brut (FR/EN)")
    min_confidence: float = Field(default=0.3, ge=0.0, le=1.0)
    include_graph: bool = Field(default=True)


class AnalyzeResponse(BaseModel):
    language: str
    entities: list[dict[str, Any]]
    grouped_entities: dict[str, list[str]]
    otrs: dict[str, Any]
    multitask_risk: dict[str, Any]
    synthesis: dict[str, Any]
    markdown_report: str
    graph: dict[str, Any] | None = None


@lru_cache(maxsize=1)
def _load_ner_extractor() -> Any:
    try:
        from src.ner.predict_ner import extract_report

        return extract_report
    except Exception as exc:
        raise RuntimeError(f"Impossible de charger src.ner.predict_ner.extract_report : {exc}") from exc


app = FastAPI(
    title="Urology Operative NLP & Clinical Decision Support API",
    version="0.2.0",
    description="Pipeline NER (ner-v5) -> Patient Entity Graph -> OTRS & Multitask Risk -> Operative Synthesis",
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_dir": MODEL_DIR,
        "model_dir_exists": os.path.exists(MODEL_DIR),
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_report(payload: AnalyzeRequest) -> AnalyzeResponse:
    try:
        extract_fn = _load_ner_extractor()
        ner_out = extract_fn(
            text=payload.text,
            model_dir=MODEL_DIR,
            min_confidence=payload.min_confidence,
        )
        if not isinstance(ner_out, dict):
            raise ValueError("extract_report doit retourner un dictionnaire.")
        ner_out.setdefault("text", payload.text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'extraction NER : {exc}") from exc

    graph_obj = build_patient_graph(
        extraction_result=ner_out,
        source_text=payload.text,
        min_confidence=payload.min_confidence,
    )
    graph_dict = graph_obj.to_dict()

    otrs_obj = compute_otrs(graph_dict)
    otrs_dict = otrs_obj.to_dict()

    report = synthesize_operative_report(
        text=payload.text,
        ner_result=ner_out,
        graph_dict=graph_dict,
        otrs_dict=otrs_dict,
    )

    return AnalyzeResponse(
        language=str(ner_out.get("language", graph_dict.get("language", "unknown"))),
        entities=list(ner_out.get("entities", [])),
        grouped_entities=report.operative_summary,
        otrs=otrs_dict,
        multitask_risk=otrs_dict.get("multitask_risk", {}),
        synthesis=report.to_dict(),
        markdown_report=report.to_markdown(),
        graph=graph_dict if payload.include_graph else None,
    )
