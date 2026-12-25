from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class OTRSResult:
    score_otrs: float
    risk_level: str
    sub_scores: dict[str, float]
    contributing_factors: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, x))))


def _extract_numeric_measurements(nodes: list[dict[str, Any]]) -> dict[str, float | None]:
    """Extrait durée opératoire (min), pertes sanguines (mL) et PSA (ng/mL) si présents."""
    duration_min: float | None = None
    blood_loss_ml: float | None = None
    psa_ng_ml: float | None = None

    for n in nodes:
        if n.get("label") != "MESURE":
            continue
        text = str(n.get("text", "")).lower().replace(",", ".")
        m = re.search(r"(\d+(?:\.\d+)?)\s*(min|mn|m|h|hr|ml|l|ng/ml|mg/l)", text)
        if not m:
            continue
        val = float(m.group(1))
        unit = m.group(2)

        if unit in {"min", "mn", "m"}:
            duration_min = max(duration_min or 0.0, val)
        elif unit in {"h", "hr"}:
            duration_min = max(duration_min or 0.0, val * 60.0)
        elif unit == "ml":
            blood_loss_ml = max(blood_loss_ml or 0.0, val)
        elif unit == "l":
            blood_loss_ml = max(blood_loss_ml or 0.0, val * 1000.0)
        elif unit == "ng/ml":
            psa_ng_ml = max(psa_ng_ml or 0.0, val)

    return {
        "duration_min": duration_min,
        "blood_loss_ml": blood_loss_ml,
        "psa_ng_ml": psa_ng_ml,
    }


def compute_otrs(graph_dict: dict[str, Any]) -> OTRSResult:
    """
    Calcule le score de risque opératoire OTRS [0.0 - 1.0] à partir d'un graphe
    généré par PatientEntityGraph.to_dict() ou sauvegardé en JSON.
    """
    nodes: list[dict[str, Any]] = list(graph_dict.get("nodes", []))
    edges: list[dict[str, Any]] = list(graph_dict.get("edges", []))
    full_text = str(graph_dict.get("text", "")).lower()

    factors: list[str] = []
    raw_logit = -1.6  # Biais de base (risque faible en l'absence d'alerte)

    # 1. Complications détectées
    complications = [n for n in nodes if n.get("label") == "COMPLICATION"]
    comp_score = min(1.0, len(complications) * 0.45)
    if complications:
        # Vérifie si le texte nie la complication ("sans complication", "no complications")
        negated = bool(
            re.search(r"\b(sans|aucune?|pas de|no|without|free of)\s+(complication|hémorragie|bleeding)", full_text)
        )
        if negated:
            comp_score *= 0.15
            factors.append(f"Complication(s) mentionnée(s) mais niée(s) : {len(complications)}")
        else:
            raw_logit += 1.8 * min(2, len(complications))
            comp_names = ", ".join(str(c.get("text", "")) for c in complications[:3])
            factors.append(f"Complication(s) détectée(s) : {comp_names}")

    # 2. Issue défavorable / conversion chirurgicale
    issues = [n for n in nodes if n.get("label") == "ISSUE"]
    issue_score = 0.0
    for iss in issues:
        t = str(iss.get("text", "")).lower()
        if any(k in t for k in ("conversion", "ouverte", "open surgery", "décès", "réintervention", "reoperation")):
            issue_score = 1.0
            raw_logit += 1.6
            factors.append(f"Issue critique détectée : {iss.get('text')}")
        elif any(k in t for k in ("suites simples", "sans incident", "uncomplicated", "uneventful")):
            raw_logit -= 0.7
            factors.append(f"Issue rassurante : {iss.get('text')}")

    # 3. Mesures quantitatives (durée opératoire, pertes sanguines, PSA)
    meas = _extract_numeric_measurements(nodes)
    meas_score = 0.0
    if meas["duration_min"] is not None:
        d = meas["duration_min"]
        if d > 180:
            meas_score += 0.45
            raw_logit += 0.9
            factors.append(f"Durée opératoire prolongée : {d:.0f} min")
        elif d > 120:
            meas_score += 0.25
            raw_logit += 0.4
            factors.append(f"Durée opératoire modérée : {d:.0f} min")

    if meas["blood_loss_ml"] is not None:
        b = meas["blood_loss_ml"]
        if b >= 500:
            meas_score += 0.5
            raw_logit += 1.1
            factors.append(f"Pertes sanguines importantes : {b:.0f} mL")
        elif b >= 250:
            meas_score += 0.25
            raw_logit += 0.45
            factors.append(f"Pertes sanguines modérées : {b:.0f} mL")

    if meas["psa_ng_ml"] is not None and meas["psa_ng_ml"] >= 10.0:
        meas_score += 0.2
        raw_logit += 0.35
        factors.append(f"Biomarqueur PSA élevé : {meas['psa_ng_ml']:.1f} ng/mL")

    meas_score = min(1.0, meas_score)

    # 4. Complexité structurelle du graphe (densité des relations à risque)
    risk_edges = [
        e
        for e in edges
        if e.get("relation") in {"GESTE_COMPLICATION", "ORGANE_COMPLICATION", "COMPLICATION_ISSUE", "GESTE_ISSUE"}
    ]
    graph_score = min(1.0, len(risk_edges) / 4.0)
    raw_logit += 0.25 * len(risk_edges)

    otrs = round(_sigmoid(raw_logit), 4)
    if otrs >= 0.70:
        risk_level = "HIGH"
    elif otrs >= 0.35:
        risk_level = "MODERATE"
    else:
        risk_level = "LOW"

    return OTRSResult(
        score_otrs=otrs,
        risk_level=risk_level,
        sub_scores={
            "complication_risk": round(comp_score, 4),
            "issue_risk": round(issue_score, 4),
            "measurement_risk": round(meas_score, 4),
            "graph_complexity_risk": round(graph_score, 4),
        },
        contributing_factors=factors or ["Aucun facteur de risque majeur détecté dans le compte-rendu."],
        metrics={
            "num_nodes": len(nodes),
            "num_edges": len(edges),
            "num_risk_edges": len(risk_edges),
            **meas,
        },
    )


if __name__ == "__main__":
    sample_path = Path("data/processed/sample_patient_graph.json")
    if not sample_path.exists():
        raise FileNotFoundError(
            f"{sample_path} introuvable. Lance d'abord : python -m src.graph.build_graph"
        )
    graph_data = json.loads(sample_path.read_text(encoding="utf-8"))
    result = compute_otrs(graph_data)
    out_path = Path("data/processed/sample_otrs_result.json")
    out_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OTRS = {result.score_otrs:.4f} ({result.risk_level}) -> {out_path}")
    for f in result.contributing_factors:
        print(f" - {f}")