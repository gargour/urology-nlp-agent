import re
from dataclasses import dataclass
from typing import List, Dict
import pandas as pd
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 42

ABBREVIATIONS_MAP = {
    r"\bATCD\b": "antécédents",
    r"\bper-op\b": "peropératoire",
    r"\bpost-op\b": "postopératoire",
    r"\bRTUP\b": "résection transurétrale de prostate",
    r"\bRTUV\b": "résection transurétrale de vessie",
    r"\bNP\b": "néphrectomie partielle",
    r"\bEBL\b": "estimated blood loss",
    r"\bOR\b": "operating room",
    r"\bTURP\b": "transurethral resection of prostate",
}


@dataclass
class ProcessedReport:
    report_id: str
    patient_id: str
    language: str
    target_backbone: str
    cleaned_text: str
    sentences: List[str]


def remove_admin_headers(text: str) -> str:
    patterns = [
        r"(?im)\b(service d['’]urologie|hôpital|clinique|date d['’]intervention|opérateur|chirurgien|dicté par)\s*[:\-–]\s*[^.\n]+(?:\.|$)",
        r"(?im)\b(admission date|discharge date|service|attending|dictated by)\s*[:\-–]\s*[^.\n]+(?:\.|$)",
        r"\[\*\*.*?\*\*\]",
    ]
    cleaned = text
    for p in patterns:
        cleaned = re.sub(p, " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()

def residual_anonymization(text: str) -> str:
    text = re.sub(r"\b\d{2}[/-]\d{2}[/-]\d{2,4}\b", "[DATE]", text)
    text = re.sub(r"\b(Dr|Pr|M\.|Mme)\s+[A-ZÉÈÊÀÂÎÔÙÇ][a-zéèêàâîôùç-]+", "[PERSONNE]", text)
    text = re.sub(r"\bIPP\s*[:#]?\s*\d+\b", "[ID_PATIENT]", text, flags=re.IGNORECASE)
    return text


def normalize_abbreviations(text: str) -> str:
    for pat, rep in ABBREVIATIONS_MAP.items():
        text = re.sub(pat, rep, text)
    return text


def route_language_and_model(text: str) -> Dict[str, str]:
    try:
        lang = detect(text)
    except Exception:
        lang = "en"
    if lang.startswith("fr"):
        return {"language": "fr", "backbone": "Dr-BERT/DrBERT-7GB"}
    return {"language": "en", "backbone": "emilyalsentzer/Bio_ClinicalBERT"}


def segment_sentences(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-ZÉÈÊÀÂÎÔÙÇ\[])", text)
    return [s.strip() for s in sentences if len(s.strip()) > 3]


def preprocess_report(report_id: str, patient_id: str, raw_text: str) -> ProcessedReport:
    s1 = remove_admin_headers(raw_text)
    s2 = residual_anonymization(s1)
    s3 = normalize_abbreviations(s2)
    routing = route_language_and_model(s3)
    sents = segment_sentences(s3)
    return ProcessedReport(
        report_id=report_id,
        patient_id=patient_id,
        language=routing["language"],
        target_backbone=routing["backbone"],
        cleaned_text=s3,
        sentences=sents,
    )


if __name__ == "__main__":
    samples = [
        {
            "report_id": "REP_001",
            "patient_id": "PAT_101",
            "text": (
                "Service d'Urologie - Opérateur: Dr Dupont - Date: 12/04/2025. "
                "Geste: NP robot-assistée avec clampage pédiculaire de 18 min. "
                "Pertes sanguines per-op estimées à 200 mL."
            ),
        },
        {
            "report_id": "REP_002",
            "patient_id": "PAT_102",
            "text": (
                "Service: Urology [**2145-3-10**] Attending: Dr Smith. "
                "Procedure: Robot-assisted radical prostatectomy. EBL 350 mL. "
                "No conversion to open surgery."
            ),
        },
    ]

    rows = []
    for item in samples:
        res = preprocess_report(item["report_id"], item["patient_id"], item["text"])
        rows.append(res.__dict__)
        print(f"[{res.report_id}] Langue={res.language} -> {res.target_backbone}")
        print(f"  Texte nettoyé : {res.cleaned_text}")

    df = pd.DataFrame(rows)
    df.to_json("data/processed/sample_preprocessed.jsonl", orient="records", lines=True, force_ascii=False)
    print("OK : data/processed/sample_preprocessed.jsonl généré.")