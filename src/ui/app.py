from __future__ import annotations

import json
import os
from typing import Any

import gradio as gr
import requests

from src.agent.synthesize import synthesize_operative_report
from src.graph.build_graph import build_patient_graph
from src.risk.score_otrs import compute_otrs

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
MODEL_DIR = os.getenv("NER_MODEL_DIR", "models/ner-v5")

SAMPLE_REPORTS = [
    "Néphrectomie partielle du rein droit par robot da Vinci, durée opératoire 110 min, pertes sanguines 180 mL, créatinine postopératoire 12 mg/L, suites simples.",
    "Néphrectomie élargie gauche par voie laparoscopique, conversion chirurgicale en chirurgie ouverte devant une hémorragie peropératoire de 650 mL, durée 210 min, thrombose veineuse postopératoire.",
    "Partial nephrectomy of the right kidney using da Vinci robot, operative time 95 min, estimated blood loss 120 mL, uneventful recovery.",
]

DARK_CSS = """
.gradio-container {
    background-color: #0b0f17 !important;
    color: #e6edf3 !important;
}
.panel-box {
    background: #131a26 !important;
    border: 1px solid #233044 !important;
    border-radius: 12px !important;
    padding: 12px !important;
}
"""


def _run_local_pipeline(text: str, min_confidence: float) -> dict[str, Any]:
    from src.ner.predict_ner import extract_report

    ner_out = extract_report(text=text, model_dir=MODEL_DIR, min_confidence=min_confidence)
    if not isinstance(ner_out, dict):
        raise ValueError("extract_report doit retourner un dictionnaire.")
    ner_out.setdefault("text", text)

    graph_dict = build_patient_graph(
        extraction_result=ner_out,
        source_text=text,
        min_confidence=min_confidence,
    ).to_dict()
    otrs_dict = compute_otrs(graph_dict).to_dict()
    report = synthesize_operative_report(
        text=text,
        ner_result=ner_out,
        graph_dict=graph_dict,
        otrs_dict=otrs_dict,
    )
    return {
        "entities": list(ner_out.get("entities", [])),
        "otrs": otrs_dict,
        "markdown_report": report.to_markdown(),
        "graph": graph_dict,
    }


def analyze_ui(text: str, min_confidence: float, use_api: bool) -> tuple[str, str, list[list[Any]], dict[str, Any]]:
    if not text or not text.strip():
        return "⚠️ Veuillez saisir ou sélectionner un compte-rendu opératoire.", "", [], {}

    result: dict[str, Any] | None = None
    if use_api:
        try:
            resp = requests.post(
                f"{API_URL}/analyze",
                json={"text": text, "min_confidence": min_confidence, "include_graph": True},
                timeout=60,
            )
            resp.raise_for_status()
            result = resp.json()
        except Exception:
            result = None

    if result is None:
        result = _run_local_pipeline(text=text, min_confidence=min_confidence)

    otrs = result.get("otrs", {})
    score = otrs.get("score_otrs", 0.0)
    level = otrs.get("risk_level", "LOW")
    badge = f"### Score OTRS : `{score}` — Niveau : **{level}**"

    md_report = str(result.get("markdown_report", ""))
    rows: list[list[Any]] = [
        [
            e.get("label", ""),
            e.get("text", ""),
            round(float(e.get("confidence", 0.0)), 3),
            f"{e.get('start', '')}:{e.get('end', '')}",
        ]
        for e in result.get("entities", [])
    ]

    graph_payload = {
        "metadata": result.get("graph", {}).get("metadata", {}),
        "otrs": otrs,
        "edges_preview": result.get("graph", {}).get("edges", [])[:15],
    }
    return badge, md_report, rows, graph_payload


def build_app() -> gr.Blocks:
    theme = gr.themes.Base(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
    ).set(
        body_background_fill="#0b0f17",
        block_background_fill="#131a26",
        block_border_color="#233044",
        input_background_fill="#0e1420",
        button_primary_background_fill="#2563eb",
        button_primary_text_color="#ffffff",
    )

    with gr.Blocks(title="Urology NLP Clinical Decision Support") as demo:
        gr.Markdown("# 🩺 Urology NLP Agent — Analyse Opératoire & Aide à la Décision")
        gr.Markdown("Pipeline **NER (`ner-v5`) → Graphe Patient → Score OTRS → Synthèse Clinique (FR/EN)**")

        with gr.Row():
            with gr.Column(scale=1, elem_classes=["panel-box"]):
                text_input = gr.Textbox(
                    label="Compte-rendu opératoire",
                    lines=6,
                    value=SAMPLE_REPORTS[0],
                    placeholder="Collez ici un compte-rendu opératoire en français ou en anglais...",
                )
                conf_slider = gr.Slider(
                    label="Seuil de confiance NER",
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    value=0.30,
                )
                use_api_chk = gr.Checkbox(
                    label="Utiliser l'API FastAPI (127.0.0.1:8000) avec repli local automatique",
                    value=True,
                )
                run_btn = gr.Button("Analyser le compte-rendu", variant="primary")
                gr.Examples(examples=[[s] for s in SAMPLE_REPORTS], inputs=[text_input], label="Exemples rapides")

            with gr.Column(scale=1, elem_classes=["panel-box"]):
                otrs_badge = gr.Markdown("### Score OTRS : —")
                md_output = gr.Markdown(label="Synthèse Clinique")

        with gr.Row():
            with gr.Column(scale=1, elem_classes=["panel-box"]):
                entities_table = gr.Dataframe(
                    headers=["Label", "Texte", "Confiance", "Span"],
                    label="Entités extraites",
                    interactive=False,
                )
            with gr.Column(scale=1, elem_classes=["panel-box"]):
                graph_json = gr.JSON(label="Graphe & métriques OTRS")

        run_btn.click(
            fn=analyze_ui,
            inputs=[text_input, conf_slider, use_api_chk],
            outputs=[otrs_badge, md_output, entities_table, graph_json],
        )

    return demo, theme, DARK_CSS


if __name__ == "__main__":
    app, theme, css = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, theme=theme, css=css)
