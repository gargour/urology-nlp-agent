from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class GuidelineChunk:
    chunk_id: str
    source: str
    topic: str
    text: str
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_UROLOGY_GUIDELINES: list[dict[str, str]] = [
    {
        "chunk_id": "eau_renal_01",
        "source": "EAU Guidelines (Renal Cell Carcinoma)",
        "topic": "nephrectomie_partielle_ischémie_rein",
        "text": (
            "Pour une néphrectomie partielle (mini-invasive ou robot-assistée), la préservation néphronique "
            "passe par la limitation de la durée d'ischémie chaude et le suivi de la fonction rénale "
            "(créatinine sérique / DFG) ainsi que des pertes sanguines peropératoires."
        ),
    },
    {
        "chunk_id": "has_renal_01",
        "source": "HAS (Parcours & Surveillance Post-Opératoire)",
        "topic": "surveillance_postop_complications",
        "text": (
            "En post-opératoire urologique, surveiller les signes d'hémorragie, d'hématurie ou de fistule "
            "urinaire, l'évolution biologique (créatinine, hémoglobine) et adapter la surveillance en cas "
            "de conversion chirurgicale ou de réintervention."
        ),
    },
    {
        "chunk_id": "eau_prostate_01",
        "source": "EAU Guidelines (Prostate Cancer)",
        "topic": "psa_biomarqueur_suivi",
        "text": (
            "Le suivi du PSA et des paramètres oncologiques/histologiques guide la surveillance "
            "post-thérapeutique et l'évaluation du risque de récidive biochimique ou locale."
        ),
    },
    {
        "chunk_id": "eau_perirop_01",
        "source": "EAU Guidelines (Perioperative Urologic Care)",
        "topic": "duree_operatoire_saignement_conversion",
        "text": (
            "Une durée opératoire prolongée, un saignement peropératoire significatif ou une conversion "
            "en chirurgie ouverte justifient une vigilance clinique accrue et une validation chirurgicale."
        ),
    },
]


def _tokenize(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-zàâäéèêëîïôöùûüç0-9]+", text.lower()) if len(tok) > 2}


class UrologyGuidelinesRAG:
    """Récupération RAG sur les guidelines EAU/HAS avec ChromaDB + repli lexical."""

    def __init__(
        self,
        chunks: list[dict[str, str]] | None = None,
        persist_dir: str | None = None,
        collection_name: str = "urology_eau_has_guidelines",
    ) -> None:
        self.chunks = [
            GuidelineChunk(
                chunk_id=c["chunk_id"],
                source=c["source"],
                topic=c["topic"],
                text=c["text"],
            )
            for c in (chunks or DEFAULT_UROLOGY_GUIDELINES)
        ]
        self._use_chroma = False
        self._collection: Any = None

        try:
            import chromadb  # type: ignore

            client = chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.EphemeralClient()
            col = client.get_or_create_collection(name=collection_name)
            existing = set(col.get().get("ids", []))
            missing = [c for c in self.chunks if c.chunk_id not in existing]
            if missing:
                col.add(
                    ids=[c.chunk_id for c in missing],
                    documents=[c.text for c in missing],
                    metadatas=[{"source": c.source, "topic": c.topic} for c in missing],
                )
            self._collection = col
            self._use_chroma = True
        except Exception:
            self._use_chroma = False

    @property
    def backend(self) -> str:
        return "chromadb" if self._use_chroma else "lexical_fallback"

    def retrieve(self, query: str, top_k: int = 2) -> list[GuidelineChunk]:
        if not query.strip():
            return []

        if self._use_chroma and self._collection is not None:
            try:
                res = self._collection.query(query_texts=[query], n_results=min(top_k, len(self.chunks)))
                ids = (res.get("ids") or [[]])[0]
                docs = (res.get("documents") or [[]])[0]
                metas = (res.get("metadatas") or [[]])[0]
                distances = (res.get("distances") or [[]])[0]
                out: list[GuidelineChunk] = []
                for idx, cid in enumerate(ids):
                    meta = metas[idx] if idx < len(metas) and metas[idx] else {}
                    doc = docs[idx] if idx < len(docs) else ""
                    dist = float(distances[idx]) if idx < len(distances) and distances[idx] is not None else 0.0
                    sim = round(max(0.0, 1.0 / (1.0 + dist)), 4)
                    out.append(
                        GuidelineChunk(
                            chunk_id=str(cid),
                            source=str(meta.get("source", "EAU / HAS")),
                            topic=str(meta.get("topic", "clinical_guideline")),
                            text=str(doc),
                            score=sim,
                        )
                    )
                if out:
                    return out
            except Exception:
                pass

        q_tokens = _tokenize(query)
        scored: list[GuidelineChunk] = []
        for c in self.chunks:
            c_tokens = _tokenize(f"{c.topic} {c.text}")
            overlap = len(q_tokens & c_tokens)
            score = round(overlap / max(1, len(q_tokens) ** 0.5), 4)
            scored.append(
                GuidelineChunk(
                    chunk_id=c.chunk_id,
                    source=c.source,
                    topic=c.topic,
                    text=c.text,
                    score=score,
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


def check_entity_factuality(source_text: str, entities: list[dict[str, Any]]) -> dict[str, Any]:
    """Vérifie que chaque entité extraite apparaît fidèlement dans le compte-rendu source."""
    norm_source = " ".join(source_text.lower().split())
    grounded: list[str] = []
    ungrounded: list[str] = []

    for ent in entities:
        ent_txt = str(ent.get("text", "")).strip()
        if not ent_txt:
            continue
        norm_ent = " ".join(ent_txt.lower().split())
        if norm_ent in norm_source:
            grounded.append(ent_txt)
        else:
            ungrounded.append(ent_txt)

    total = len(grounded) + len(ungrounded)
    score = round(len(grounded) / total, 4) if total > 0 else 1.0
    return {
        "grounded_count": len(grounded),
        "ungrounded_count": len(ungrounded),
        "factuality_score": score,
        "ungrounded_entities": ungrounded,
    }


if __name__ == "__main__":
    rag = UrologyGuidelinesRAG()
    hits = rag.retrieve("néphrectomie partielle rein créatinine pertes sanguines", top_k=2)
    print(f"Backend RAG : {rag.backend}")
    print(json.dumps([h.to_dict() for h in hits], ensure_ascii=False, indent=2))
