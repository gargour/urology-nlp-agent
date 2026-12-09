import json
from pathlib import Path

from convert_to_bio import spans_to_bio
from evaluate_ner import evaluate_model

REALISTIC_HOLD_OUT = [
    {
        "report_id": "REAL_FR_01",
        "text": "Sous anesthésie générale, réalisation d'une néphrectomie partielle gauche par voie coelioscopique robot-assistée. Après clampage sélectif de l'artère rénale durant 16 min, tumorectomie d'un nodule de 2,4 cm. Pertes sanguines évaluées à 180 mL. Aucune complication peropératoire. Créatininémie à J1 mesurée à 92 µmol/L.",
        "entities": [
            ("néphrectomie partielle gauche", "GESTE"),
            ("clampage sélectif", "GESTE"),
            ("artère rénale", "ORGANE"),
            ("16 min", "MESURE"),
            ("tumorectomie", "GESTE"),
            ("2,4 cm", "MESURE"),
            ("180 mL", "MESURE"),
            ("Aucune complication peropératoire", "ISSUE"),
            ("Créatininémie", "BIOMARQUEUR"),
            ("92 µmol/L", "MESURE"),
        ],
    },
    {
        "report_id": "REAL_FR_02",
        "text": "Patient opéré d'une prostatectomie radicale avec curage ganglionnaire étendu. Le PSA total préopératoire était de 11,6 ng/mL. Hémostase soigneuse à la pince bipolaire. Apparition d'une lymphocèle pelvienne symptomatique à J7. Sortie à domicile à J9 après drainage.",
        "entities": [
            ("prostatectomie radicale", "GESTE"),
            ("curage ganglionnaire étendu", "GESTE"),
            ("PSA total", "BIOMARQUEUR"),
            ("11,6 ng/mL", "MESURE"),
            ("Hémostase", "GESTE"),
            ("pince bipolaire", "INSTRUMENT"),
            ("lymphocèle pelvienne symptomatique", "COMPLICATION"),
            ("Sortie à domicile à J9", "ISSUE"),
        ],
    },
    {
        "report_id": "REAL_FR_03",
        "text": "Urétéroscopie souple droite avec fragmentation au laser Holmium d'un calcul caliciel de 9 mm. Pose d'une sonde JJ en fin de geste. Hémoglobine stable à 13,4 g/dL. Clairance complète des fragments lithiasiques.",
        "entities": [
            ("Urétéroscopie souple droite", "GESTE"),
            ("fragmentation", "GESTE"),
            ("laser Holmium", "INSTRUMENT"),
            ("9 mm", "MESURE"),
            ("sonde JJ", "INSTRUMENT"),
            ("Hémoglobine", "BIOMARQUEUR"),
            ("13,4 g/dL", "MESURE"),
            ("Clairance complète des fragments lithiasiques", "ISSUE"),
        ],
    },
    {
        "report_id": "REAL_FR_04",
        "text": "Résection transurétrale de vessie au résectoscope monopolaire pour une lésion papillaire de 3 cm du trigone vésical. Perforation vésicale sous-péritonéale minime traitée par maintien de la sonde vésicale pendant 5 jours.",
        "entities": [
            ("Résection transurétrale de vessie", "GESTE"),
            ("résectoscope monopolaire", "INSTRUMENT"),
            ("3 cm", "MESURE"),
            ("trigone vésical", "ORGANE"),
            ("Perforation vésicale sous-péritonéale minime", "COMPLICATION"),
            ("sonde vésicale", "INSTRUMENT"),
        ],
    },
    {
        "report_id": "REAL_EN_01",
        "text": "The patient underwent a robot-assisted partial nephrectomy for a 3.1 cm exophytic mass on the right kidney. Warm ischemia time was 17 minutes and blood loss was 200 mL. Postoperative serum creatinine remained stable at 1.1 mg/dL with uneventful postoperative recovery.",
        "entities": [
            ("robot-assisted partial nephrectomy", "GESTE"),
            ("3.1 cm", "MESURE"),
            ("right kidney", "ORGANE"),
            ("17 minutes", "MESURE"),
            ("200 mL", "MESURE"),
            ("serum creatinine", "BIOMARQUEUR"),
            ("1.1 mg/dL", "MESURE"),
            ("uneventful postoperative recovery", "ISSUE"),
        ],
    },
    {
        "report_id": "REAL_EN_02",
        "text": "Radical cystectomy with pelvic lymph node dissection performed. Preoperative lactate dehydrogenase was 245 U/L. Intraoperative bleeding of 750 mL controlled with Hem-o-lok clips. Discharged on postoperative day 8.",
        "entities": [
            ("Radical cystectomy", "GESTE"),
            ("pelvic lymph node dissection", "GESTE"),
            ("lactate dehydrogenase", "BIOMARQUEUR"),
            ("245 U/L", "MESURE"),
            ("Intraoperative bleeding", "COMPLICATION"),
            ("750 mL", "MESURE"),
            ("Hem-o-lok clips", "INSTRUMENT"),
            ("Discharged on postoperative day 8", "ISSUE"),
        ],
    },
    {
        "report_id": "REAL_EN_03",
        "text": "Percutaneous nephrolithotomy performed on the left ureter and renal pelvis using a pneumatic lithotripter. Transient gross hematuria resolved spontaneously. Postoperative eGFR measured at 74 mL/min.",
        "entities": [
            ("Percutaneous nephrolithotomy", "GESTE"),
            ("left ureter", "ORGANE"),
            ("renal pelvis", "ORGANE"),
            ("pneumatic lithotripter", "INSTRUMENT"),
            ("Transient gross hematuria", "COMPLICATION"),
            ("eGFR", "BIOMARQUEUR"),
            ("74 mL/min", "MESURE"),
        ],
    },
    {
        "report_id": "REAL_EN_04",
        "text": "Transurethral resection of prostate using a bipolar resectoscope. Resected tissue weight was 42 g. Preoperative serum PSA was 7.9 ng/mL. No intraoperative complications reported.",
        "entities": [
            ("Transurethral resection of prostate", "GESTE"),
            ("bipolar resectoscope", "INSTRUMENT"),
            ("42 g", "MESURE"),
            ("serum PSA", "BIOMARQUEUR"),
            ("7.9 ng/mL", "MESURE"),
            ("No intraoperative complications", "ISSUE"),
        ],
    },
]


def main():
    out_path = Path("data/processed/holdout_realistic.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, item in enumerate(REALISTIC_HOLD_OUT, start=1):
        text = item["text"]
        spans = []
        for ent_text, label in item["entities"]:
            pos = text.find(ent_text)
            if pos != -1:
                spans.append((pos, pos + len(ent_text), label))
            else:
                print(f"[AVERTISSEMENT] Introuvable dans {item['report_id']}: {ent_text}")
        tokens, tags = spans_to_bio(text, spans)
        rows.append({
            "id": idx,
            "report_id": item["report_id"],
            "tokens": tokens,
            "ner_tags": tags,
        })

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Jeu de test réaliste généré ({len(rows)} rapports) -> {out_path}")
    evaluate_model(out_path, "models/ner-v3", show_errors=True)


if __name__ == "__main__":
    main()