import json
import random
from pathlib import Path
from convert_to_bio import spans_to_bio

FR_TEMPLATES = [
    (
        "Sous anesthésie générale, réalisation d'une {geste} par abord mini-invasif avec {instrument}. "
        "Dissection au niveau de {organe} pendant {mesure1}. Pertes sanguines estimées à {mesure2}. "
        "{comp_or_issue}. Dosage à J1 de {biom} à {mesure3}."
    ),
    (
        "Patient opéré d'une {geste} sur {organe} à l'aide de {instrument}. "
        "Lésion mesurée à {mesure1}. {comp_or_issue}. "
        "Le bilan biologique montre une {biom} à {mesure2}, permettant {issue}."
    ),
    (
        "Compte-rendu opératoire : {geste} intégrant le contrôle de {organe} par {instrument}. "
        "Temps opératoire de {mesure1}, saignement de {mesure2}. "
        "Surveillance de {biom} ({mesure3}). Évolution : {issue}."
    ),
    (
        "Au bloc, {geste} conduite sur {organe} avec utilisation d'un {instrument}. "
        "Durée : {mesure1}, volume perdu : {mesure2}. "
        "On note {comp_or_issue}. Contrôle de {biom} à {mesure3} ; {issue}."
    ),
    (
        "Indication : pathologie de {organe}. Geste réalisé : {geste} via {instrument}. "
        "Taille de {mesure1}, saignement peropératoire de {mesure2}. "
        "Complication ou suite : {comp_or_issue}. Taux post-opératoire de {biom} : {mesure3}."
    ),
    (
        "Intervention chirurgicale par {geste} avec {instrument} au contact de {organe}. "
        "Clampage de {mesure1} et hémostase après {mesure2} de pertes. "
        "Suites marquées par {comp_or_issue}. {biom} mesuré à {mesure3} à J2."
    ),
]

EN_TEMPLATES = [
    (
        "Under general anesthesia, the patient underwent {geste} using {instrument}. "
        "Careful dissection around the {organe} required {mesure1} with blood loss of {mesure2}. "
        "{comp_or_issue}. Postoperative {biom} remained at {mesure3}."
    ),
    (
        "Surgical management of {organe} lesion via {geste} assisted by {instrument}. "
        "Mass size was {mesure1}. {comp_or_issue}. "
        "Follow-up {biom} was {mesure2}, resulting in {issue}."
    ),
    (
        "Operative note: {geste} performed on the {organe} utilizing {instrument}. "
        "Total operative time reached {mesure1} and estimated blood loss was {mesure2}. "
        "Clinical course showed {comp_or_issue}. Lab check: {biom} at {mesure3}; {issue}."
    ),
    (
        "Procedure on the {organe}: {geste} with {instrument}. "
        "Measured lesion: {mesure1}, blood loss {mesure2}. "
        "Observed event: {comp_or_issue}. Post-op {biom} level recorded at {mesure3}."
    ),
    (
        "The patient was treated with {geste} for a {organe} condition using {instrument}. "
        "Ischemia time was {mesure1} and bleeding totaled {mesure2}. "
        "{comp_or_issue}. Day 1 {biom} was {mesure3} with {issue}."
    ),
]

FR_POOL = {
    "GESTE": [
        "néphrectomie partielle droite",
        "néphrectomie élargie gauche",
        "prostatectomie radicale coelioscopique",
        "résection transurétrale de la prostate",
        "résection transurétrale de vessie",
        "urétéroscopie souple droite",
        "lithotritie laser endoscopique",
        "cystectomie totale",
        "néphrolithotomie percutanée",
        "biopsies prostatiques ciblées",
        "surrénalectomie droite laparoscopique",
        "curage ganglionnaire pelvien",
        "anastomose urétéro-vésicale",
        "clampage sélectif",
        "tumorectomie",
    ],
    "ORGANE": [
        "rein droit",
        "rein gauche",
        "artère rénale",
        "veine rénale",
        "prostate",
        "vessie",
        "trigone vésical",
        "uretère gauche",
        "calice inférieur",
        "bandelettes neuro-vasculaires",
        "pédicule rénal",
        "paroi vésicale postérieure",
    ],
    "INSTRUMENT": [
        "robot Da Vinci Xi",
        "résectoscope bipolaire",
        "résectoscope monopolaire",
        "laser Holmium-YAG",
        "sonde JJ Ch 6",
        "sonde vésicale",
        "pince LigaSure",
        "pince bipolaire",
        "clips Hem-o-lok",
        "ballonnet NephroMax",
        "lithotripteur ultrasonique",
    ],
    "COMPLICATION": [
        "hémorragie peropératoire",
        "plaie rectale minime",
        "fistule anastomotique minime",
        "fièvre post-opératoire",
        "hématurie macroscopique transitoire",
        "lymphocèle pelvienne post-opératoire",
        "pic hypertensif peropératoire",
        "saignement peropératoire modéré",
        "perforation vésicale sous-péritonéale minime",
    ],
    "ISSUE": [
        "suites opératoires simples",
        "aucune complication peropératoire",
        "sortie à domicile à J3",
        "ablation de la sonde vésicale à J2",
        "clairance complète des fragments lithiasiques",
        "reprise immédiate de la diurèse",
        "fonction rénale conservée",
        "cicatrisation primaire sans hématome",
    ],
    "BIOMARQUEUR": [
        "PSA total",
        "créatininémie",
        "hémoglobine",
        "DFG",
        "AFP",
        "hCG",
        "LDH",
        "métanéphrines urinaires",
    ],
    "MESURE": [
        "95 min",
        "150 mL",
        "3,2 cm",
        "18 minutes",
        "8,4 ng/mL",
        "85 µmol/L",
        "10,2 g/dL",
        "68 mL/min",
        "11 mm",
        "38,9 °C",
        "45 ng/mL",
        "2,4 cm",
    ],
}

EN_POOL = {
    "GESTE": [
        "robot-assisted radical prostatectomy",
        "laparoscopic partial nephrectomy",
        "transurethral resection of bladder tumor",
        "transurethral resection of prostate",
        "percutaneous nephrolithotomy",
        "radical cystectomy",
        "pelvic lymph node dissection",
        "flexible ureteroscopy with laser lithotripsy",
        "open radical nephrectomy",
    ],
    "ORGANE": [
        "right kidney",
        "left renal mass",
        "posterior bladder wall",
        "renal artery",
        "prostate gland",
        "left ureter",
        "renal pelvis",
        "neurovascular bundles",
    ],
    "INSTRUMENT": [
        "Da Vinci Xi system",
        "monopolar loop",
        "Amplatz dilators",
        "pneumatic lithotripter",
        "Holmium laser fiber",
        "bipolar resectoscope",
        "double-J stent",
        "Hem-o-lok clips",
    ],
    "COMPLICATION": [
        "postoperative paralytic ileus",
        "intraoperative bleeding",
        "transient gross hematuria",
        "minor capsular tear",
        "postoperative fever",
        "urine leak",
    ],
    "ISSUE": [
        "no intraoperative complications",
        "no conversion to open surgery",
        "discharged on postoperative day 2",
        "stone-free status confirmed",
        "uneventful postoperative recovery",
        "resolved conservatively on day 4",
    ],
    "BIOMARQUEUR": [
        "serum PSA",
        "eGFR",
        "hemoglobin",
        "serum creatinine",
        "white blood cell count",
        "lactate dehydrogenase",
    ],
    "MESURE": [
        "350 mL",
        "14 minutes",
        "2.8 cm",
        "78 mL/min",
        "1.8 g/dL",
        "340 min",
        "6.5 ng/mL",
        "12 mm",
        "1.1 mg/dL",
    ],
}


def build_report(idx: int, lang: str, rng: random.Random) -> dict:
    pool = FR_POOL if lang == "FR" else EN_POOL
    templates = FR_TEMPLATES if lang == "FR" else EN_TEMPLATES
    tpl = rng.choice(templates)

    geste = rng.choice(pool["GESTE"])
    organe = rng.choice(pool["ORGANE"])
    instrument = rng.choice(pool["INSTRUMENT"])
    biom = rng.choice(pool["BIOMARQUEUR"])
    issue = rng.choice(pool["ISSUE"])
    m1, m2, m3 = rng.sample(pool["MESURE"], 3)

    if rng.random() < 0.35:
        geste = geste.capitalize()

    has_comp = rng.random() < 0.75
    comp = rng.choice(pool["COMPLICATION"]) if has_comp else None
    comp_or_issue = comp if has_comp else rng.choice(pool["ISSUE"])

    text = tpl.format(
        geste=geste,
        organe=organe,
        instrument=instrument,
        mesure1=m1,
        mesure2=m2,
        mesure3=m3,
        comp_or_issue=comp_or_issue,
        biom=biom,
        issue=issue,
    )

    candidates = [
        (geste, "GESTE"),
        (organe, "ORGANE"),
        (instrument, "INSTRUMENT"),
        (biom, "BIOMARQUEUR"),
        (issue, "ISSUE"),
        (m1, "MESURE"),
        (m2, "MESURE"),
        (m3, "MESURE"),
    ]
    if has_comp and comp:
        candidates.append((comp, "COMPLICATION"))
    else:
        candidates.append((comp_or_issue, "ISSUE"))

    span_tuples = []
    for ent_text, label in candidates:
        start = 0
        while True:
            pos = text.find(ent_text, start)
            if pos == -1:
                break
            span_tuples.append((pos, pos + len(ent_text), label))
            start = pos + len(ent_text)

    tokens, tags = spans_to_bio(text, span_tuples)
    return {
        "id": idx,
        "report_id": f"SYN_{lang}_{idx:03d}",
        "tokens": tokens,
        "ner_tags": tags,
    }


def main():
    rng = random.Random(42)
    samples = []
    for i in range(1, 71):
        samples.append(build_report(i, "FR", rng))
    for i in range(71, 141):
        samples.append(build_report(i, "EN", rng))

    out_path = Path("data/processed/synthetic_ner_bio.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"Généré {len(samples)} rapports synthétiques annotés -> {out_path}")


if __name__ == "__main__":
    main()