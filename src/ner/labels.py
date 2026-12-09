ENTITIES = [
    "GESTE",
    "ORGANE",
    "COMPLICATION",
    "INSTRUMENT",
    "MESURE",
    "ISSUE",
    "BIOMARQUEUR",
]

LABEL_LIST = ["O"] + [
    f"{prefix}-{ent}" for ent in ENTITIES for prefix in ("B", "I")
]

LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}