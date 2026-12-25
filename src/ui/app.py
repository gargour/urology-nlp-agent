from __future__ import annotations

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

MODERN_DARK_CSS = """
:root {
    --bg-main: #090d16;
    --bg-card: #111827;
    --bg-input: #0b1120;
    --border-subtle: #1f2937;
    --border-accent: #3b82f6;
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
}

body, .gradio-container {
    background-color: var(--bg-main) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}

.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container h4,
.gradio-container p,
.gradio-container li,
.gradio-container span,
.gradio-container label {
    color: var(--text-primary) !important;
}

.gradio-container code {
    background: #1e293b !important;
    color: #38bdf8 !important;
    border: 1px solid #334155 !important;
    padding: 2px 7px !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
}

.hero-card {
    background: linear-gradient(135deg, #0f172a 0%, #111827 60%, #172554 100%) !important;
    border: 1px solid #1e3a8a !important;
    border-radius: 16px !important;
    padding: 22px 26px !important;
    margin-bottom: 14px !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35) !important;
}

.hero-card h1 {
    margin: 0 0 6px 0 !important;
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    color: #f8fafc !important;
}

.hero-card p {
    margin: 0 !important;
    font-size: 0.98rem !important;
    color: #cbd5e1 !important;
}

.panel-box {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    padding: 16px !important;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25) !important;
}

textarea, input[type="text"], input[type="number"] {
    background-color: var(--bg-input) !important;
    color: #f8fafc !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
}

textarea::placeholder {
    color: #64748b !important;
}

textarea:focus, input:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.25) !important;
    outline: none !important;
}

.gr-button-primary, button.primary {
    background: linear-gradient(90deg, #2563eb 0%, #0284c7 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 11px 18px !important;
    transition: transform 0.15s ease, filter 0.15s ease !important;
}

.gr-button-primary:hover, button.primary:hover {
    filter: brightness(1.1) !important;
    transform: translateY(-1px) !important;
}

.examples-table button, .gallery-item, .gr-samples-table tr td {
    background: #0f172a !important;
    color: #e2e8f0 !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
}

.examples-table button:hover, .gr-samples-table tr:hover td {
    background: #1e293b !important;
    border-color: #3b82f6 !important;
}

.otrs-card {
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border: 1px solid #334155;
    background: #0f172a;
}

.otrs-low {
    border-left: 5px solid #10b981;
    background: rgba(16, 185, 129, 0.10);
}

.otrs-moderate {
    border-left: 5px solid #f59e0b;
    background: rgba(245, 158, 11, 0.12);
}

.otrs-high {
    border-left: 5px solid #ef4444;
    background: rgba(239, 68, 68, 0.14);
}

.otrs-score {
    font-size: 1.6rem;
    font-weight: 800;
    color: #f8fafc;
}

.otrs-badge {
    font-size: 0.85rem;
    font-weight: 700;
    padding: 5px 12px;
    border-radius: 999px;
    letter-spacing: 0.5px;
    color: #ffffff;
}

.badge-low { background: #059669; }
.badge-moderate { background: #d97706; }
.badge-high { background: #dc2626; }

table {
    color: #f1f5f9 !important;
    background: #0b1120 !important;
}

thead th {
    background: #1e293b !important;
    color: #f8fafc !important;
    border-color: #334155 !important;
}

tbody td {
    color: #e2e8f0 !important;
    border-color: #1f2937 !important;
}

.prose, .markdown-text {
    color: #e2e8f0 !important;
}
"""


def _render_otrs_card(score: float | str, level: str) -> str:
    lvl = str(level).upper()
    if lvl == "HIGH":
        card_cls, badge_cls, label_fr = "otrs-high", "badge-high", "RISQUE ÉLEVÉ"
    elif lvl == "MODERATE":
        card_cls, badge_cls, label_fr = "otrs-moderate", "badge-moderate", "RISQUE MODÉRÉ"
    elif lvl == "LOW":
        card_cls, badge_cls, label_fr = "otrs-low", "badge-low", "RISQUE FAIBLE"
    else:
        return """
        <div class="otrs-card">
            <div>
                <div style="font-size:0.85rem;color:#94a3b8;">Score de Risque Opératoire (OTRS)</div>
                <div class="otrs-score">—</div>
            </div>
            <span class="otrs-badge" style="background:#334155;">EN ATTENTE</span>
        </div>
        """

    score_fmt = f"{float(score):.4f}" if isinstance(score, (int, float)) else str(score)
    return f"""
    <div class="otrs-card {card_cls}">
        <div>
            <div style="font-size:0.85rem;color:#cbd5e1;margin-bottom:2px;">Score de Risque Opératoire (OTRS)</div>
            <div class="otrs-score">{score_fmt}</div>
        </div>
        <span class="otrs-badge {badge_cls}">{lvl} · {label_fr}</span>
    </div>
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
        return _render_otrs_card("—", ""), "Veuillez saisir ou sélectionner un compte-rendu opératoire.", [], {}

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
    badge_html = _render_otrs_card(score, level)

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
    return badge_html, md_report, rows, graph_payload


def build_app() -> tuple[gr.Blocks, gr.themes.Base, str]:
    theme = gr.themes.Base(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
    ).set(
        body_background_fill="#090d16",
        body_text_color="#f8fafc",
        body_text_color_subdued="#cbd5e1",
        block_background_fill="#111827",
        block_border_color="#1f2937",
        block_label_text_color="#e2e8f0",
        block_title_text_color="#f8fafc",
        input_background_fill="#0b1120",
        input_border_color="#334155",
        input_placeholder_color="#64748b",
        button_primary_background_fill="#2563eb",
        button_primary_text_color="#ffffff",
        button_secondary_background_fill="#1e293b",
        button_secondary_text_color="#f8fafc",
        table_even_background_fill="#0f172a",
        table_odd_background_fill="#111827",
    )

    with gr.Blocks(title="Urology NLP Clinical Decision Support") as demo:
        gr.HTML(
            """
            <div class="hero-card">
                <h1>🩺 Urology NLP Agent — Analyse Opératoire &amp; Aide à la Décision</h1>
                <p>Pipeline bilingue <strong>FR/EN</strong> : NER (<code>ner-v5</code>) → Graphe Patient → Score OTRS → Synthèse Clinique</p>
            </div>
            """
        )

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
                run_btn = gr.Button("🔍 Analyser le compte-rendu", variant="primary")
                gr.Examples(
                    examples=[[s] for s in SAMPLE_REPORTS],
                    inputs=[text_input],
                    label="Exemples rapides",
                )

            with gr.Column(scale=1, elem_classes=["panel-box"]):
                otrs_badge = gr.HTML(_render_otrs_card("—", ""))
                md_output = gr.Markdown(
                    value="*Cliquez sur **Analyser le compte-rendu** pour afficher la synthèse clinique structurée.*"
                )

        with gr.Row():
            with gr.Column(scale=1, elem_classes=["panel-box"]):
                entities_table = gr.Dataframe(
                    headers=["Label", "Texte", "Confiance", "Span"],
                    label="Entités cliniques extraites",
                    interactive=False,
                )
            with gr.Column(scale=1, elem_classes=["panel-box"]):
                graph_json = gr.JSON(label="Graphe patient & métriques OTRS")

        run_btn.click(
            fn=analyze_ui,
            inputs=[text_input, conf_slider, use_api_chk],
            outputs=[otrs_badge, md_output, entities_table, graph_json],
        )

    return demo, theme, MODERN_DARK_CSS


if __name__ == "__main__":
    app, theme, css = build_app()
    app.launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")), theme=theme, css=css)
