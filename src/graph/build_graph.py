from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ENTITY_TYPES = [
    "GESTE",
    "ORGANE",
    "COMPLICATION",
    "INSTRUMENT",
    "MESURE",
    "ISSUE",
    "BIOMARQUEUR",
]

CLINICAL_PAIR_RELATIONS: dict[frozenset[str], tuple[str, float]] = {
    frozenset({"GESTE", "ORGANE"}): ("GESTE_ORGANE", 1.0),
    frozenset({"GESTE", "INSTRUMENT"}): ("GESTE_INSTRUMENT", 0.9),
    frozenset({"GESTE", "MESURE"}): ("GESTE_MESURE", 0.8),
    frozenset({"GESTE", "COMPLICATION"}): ("GESTE_COMPLICATION", 1.0),
    frozenset({"GESTE", "ISSUE"}): ("GESTE_ISSUE", 0.9),
    frozenset({"COMPLICATION", "ISSUE"}): ("COMPLICATION_ISSUE", 0.95),
    frozenset({"BIOMARQUEUR", "MESURE"}): ("BIOMARKER_MESURE", 0.95),
    frozenset({"ORGANE", "COMPLICATION"}): ("ORGANE_COMPLICATION", 0.9),
}


@dataclass
class GraphNode:
    node_id: int
    label: str
    text: str
    start: int
    end: int
    confidence: float
    sentence_idx: int


@dataclass
class GraphEdge:
    source: int
    target: int
    relation: str
    weight: float
    same_sentence: bool
    char_distance: int


@dataclass
class PatientEntityGraph:
    language: str
    text: str
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "text": self.text,
            "nodes": [asdict(n) for n in self.nodes],
            "edges": [asdict(e) for e in self.edges],
            "metadata": self.metadata,
        }

    def to_gnn_arrays(self) -> dict[str, list[list[float | int]]]:
        label_to_idx = {lbl: idx for idx, lbl in enumerate(ENTITY_TYPES)}
        node_features: list[list[float | int]] = []
        for n in self.nodes:
            one_hot = [1 if label_to_idx.get(n.label) == i else 0 for i in range(len(ENTITY_TYPES))]
            node_features.append([*one_hot, round(float(n.confidence), 4)])

        if not self.edges:
            return {
                "node_features": node_features,
                "edge_index": [[], []],
                "edge_weight": [],
            }

        sources = [e.source for e in self.edges]
        targets = [e.target for e in self.edges]
        weights = [round(float(e.weight), 4) for e in self.edges]
        return {
            "node_features": node_features,
            "edge_index": [sources, targets],
            "edge_weight": weights,
        }

    def save_json(self, output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["gnn_arrays"] = self.to_gnn_arrays()
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    if not text:
        return [(0, 0)]
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"[.!?\n]+(?:\s+|$)", text):
        end = match.end()
        if end > start:
            spans.append((start, end))
        start = end
    if start < len(text):
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def _find_sentence_idx(char_pos: int, sent_spans: list[tuple[int, int]]) -> int:
    for idx, (s_start, s_end) in enumerate(sent_spans):
        if s_start <= char_pos < s_end:
            return idx
    return max(0, len(sent_spans) - 1)


def _score_edge(
    src: GraphNode,
    dst: GraphNode,
    max_char_window: int,
) -> GraphEdge | None:
    char_dist = max(0, dst.start - src.end)
    same_sent = src.sentence_idx == dst.sentence_idx

    if not same_sent and char_dist > max_char_window:
        return None

    pair_key = frozenset({src.label, dst.label})
    if pair_key in CLINICAL_PAIR_RELATIONS:
        relation, base_weight = CLINICAL_PAIR_RELATIONS[pair_key]
    else:
        relation, base_weight = "CO_OCCURRENCE", 0.5

    proximity_factor = 1.0 if same_sent else max(0.35, 1.0 - (char_dist / max_char_window) * 0.5)
    conf_factor = (src.confidence + dst.confidence) / 2.0
    weight = round(base_weight * proximity_factor * max(0.25, conf_factor), 4)

    return GraphEdge(
        source=src.node_id,
        target=dst.node_id,
        relation=relation,
        weight=weight,
        same_sentence=same_sent,
        char_distance=char_dist,
    )


def build_patient_graph(
    extraction_result: dict[str, Any],
    source_text: str | None = None,
    min_confidence: float = 0.0,
    max_char_window: int = 180,
    bidirectional: bool = False,
) -> PatientEntityGraph:
    text = source_text if source_text is not None else str(extraction_result.get("text", ""))
    language = str(extraction_result.get("language", "unknown"))
    raw_entities: list[dict[str, Any]] = list(extraction_result.get("entities", []))

    sorted_ents = sorted(
        [e for e in raw_entities if float(e.get("confidence", 1.0)) >= min_confidence],
        key=lambda e: (int(e.get("start", 0)), int(e.get("end", 0))),
    )

    sent_spans = _sentence_spans(text)
    nodes: list[GraphNode] = []
    for idx, ent in enumerate(sorted_ents):
        start = int(ent.get("start", 0))
        end = int(ent.get("end", start))
        nodes.append(
            GraphNode(
                node_id=idx,
                label=str(ent.get("label", "UNKNOWN")),
                text=str(ent.get("text", text[start:end] if text else "")),
                start=start,
                end=end,
                confidence=float(ent.get("confidence", 1.0)),
                sentence_idx=_find_sentence_idx(start, sent_spans),
            )
        )

    edges: list[GraphEdge] = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            edge = _score_edge(nodes[i], nodes[j], max_char_window=max_char_window)
            if edge is not None:
                edges.append(edge)
                if bidirectional:
                    edges.append(
                        GraphEdge(
                            source=edge.target,
                            target=edge.source,
                            relation=edge.relation,
                            weight=edge.weight,
                            same_sentence=edge.same_sentence,
                            char_distance=edge.char_distance,
                        )
                    )

    label_counts = {lbl: sum(1 for n in nodes if n.label == lbl) for lbl in ENTITY_TYPES}
    metadata = {
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "num_sentences": len(sent_spans),
        "entity_counts": label_counts,
    }

    return PatientEntityGraph(
        language=language,
        text=text,
        nodes=nodes,
        edges=edges,
        metadata=metadata,
    )


if __name__ == "__main__":
    sample_text = (
        "Néphrectomie partielle du rein droit par robot da Vinci, durée opératoire 110 min, "
        "pertes sanguines 180 mL, créatinine postopératoire 12 mg/L, suites simples."
    )
    try:
        from src.ner.predict_ner import extract_report

        ner_out = extract_report(text=sample_text, model_dir="models/ner-v5", min_confidence=0.3)
        ner_out["text"] = sample_text
    except Exception as exc:
        print(f"Info: fallback sur un exemple d'entités ({exc})")
        ner_out = {
            "language": "fr",
            "text": sample_text,
            "entities": [
                {"label": "GESTE", "text": "Néphrectomie partielle", "start": 0, "end": 22, "confidence": 0.97},
                {"label": "ORGANE", "text": "rein droit", "start": 26, "end": 36, "confidence": 0.96},
                {"label": "INSTRUMENT", "text": "robot da Vinci", "start": 41, "end": 55, "confidence": 0.95},
                {"label": "MESURE", "text": "110 min", "start": 75, "end": 82, "confidence": 0.98},
                {"label": "MESURE", "text": "180 mL", "start": 102, "end": 108, "confidence": 0.98},
                {"label": "BIOMARQUEUR", "text": "créatinine", "start": 110, "end": 120, "confidence": 0.94},
                {"label": "MESURE", "text": "12 mg/L", "start": 138, "end": 145, "confidence": 0.97},
                {"label": "ISSUE", "text": "suites simples", "start": 147, "end": 161, "confidence": 0.92},
            ],
        }

    graph = build_patient_graph(ner_out)
    out_file = graph.save_json("data/processed/sample_patient_graph.json")
    print(f"Graphe généré : {graph.metadata['num_nodes']} nœuds, {graph.metadata['num_edges']} arêtes -> {out_file}")
