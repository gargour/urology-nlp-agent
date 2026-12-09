from typing import List, Set
import pandas as pd

# Préfixes / codes fréquents en urologie (prostate, rein, uretère, vessie, lithiase/HBP)
UROLOGY_ICD10_PREFIXES: Set[str] = {
    "C61",  # Tumeur maligne de la prostate
    "C64",  # Tumeur maligne du rein
    "C65",  # Tumeur maligne du bassinet du rein
    "C66",  # Tumeur maligne de l'uretère
    "C67",  # Tumeur maligne de la vessie
    "N20",  # Calcul du rein et de l'uretère
    "N40",  # Hyperplasie de la prostate
}

UROLOGY_ICD9_PREFIXES: Set[str] = {
    "185",   # Malignant neoplasm of prostate
    "189.0", # Malignant neoplasm of kidney
    "188",   # Malignant neoplasm of bladder
    "60.5",  # Radical prostatectomy
    "55.4",  # Partial excision of kidney (néphrectomie partielle)
    "55.5",  # Nephrectomy
    "57.7",  # Cystectomy
}


def is_urology_code(code: str, version: str = "10") -> bool:
    if not code or pd.isna(code):
        return False
    norm = str(code).strip().upper().replace(".", "")
    prefixes = UROLOGY_ICD10_PREFIXES if str(version) == "10" else UROLOGY_ICD9_PREFIXES
    norm_prefixes = {p.replace(".", "").upper() for p in prefixes}
    return any(norm.startswith(p) for p in norm_prefixes)


def filter_urology_reports(
    reports_df: pd.DataFrame,
    diagnoses_df: pd.DataFrame,
    code_col: str = "icd_code",
    version_col: str = "icd_version",
    subject_col: str = "subject_id",
    hadm_col: str = "hadm_id",
) -> pd.DataFrame:
    """Filtre les rapports associés à au moins un code ICD-9/10 urologique."""
    diag = diagnoses_df.copy()
    diag["_is_uro"] = diag.apply(
        lambda r: is_urology_code(r.get(code_col, ""), r.get(version_col, "10")),
        axis=1,
    )
    uro_diag = diag[diag["_is_uro"]]

    merge_keys: List[str] = [k for k in [subject_col, hadm_col] if k in reports_df.columns and k in uro_diag.columns]
    if not merge_keys:
        raise ValueError("Aucune clé commune trouvée entre reports_df et diagnoses_df.")

    valid_pairs = uro_diag[merge_keys].drop_duplicates()
    filtered = reports_df.merge(valid_pairs, on=merge_keys, how="inner")
    return filtered.drop_duplicates(subset=["report_id"] if "report_id" in filtered.columns else None)


if __name__ == "__main__":
    # Jeu de test local pour vérifier le filtrage avant d'avoir les tables MIMIC
    sample_reports = pd.DataFrame([
        {"report_id": "R1", "subject_id": 1001, "hadm_id": 5001, "text": "Partial nephrectomy performed."},
        {"report_id": "R2", "subject_id": 1002, "hadm_id": 5002, "text": "Coronary angioplasty note."},
        {"report_id": "R3", "subject_id": 1003, "hadm_id": 5003, "text": "Radical prostatectomy with lymph node dissection."},
    ])
    sample_diags = pd.DataFrame([
        {"subject_id": 1001, "hadm_id": 5001, "icd_code": "C64.9", "icd_version": "10"},
        {"subject_id": 1002, "hadm_id": 5002, "icd_code": "I25.10", "icd_version": "10"},
        {"subject_id": 1003, "hadm_id": 5003, "icd_code": "60.5", "icd_version": "9"},
    ])

    out = filter_urology_reports(sample_reports, sample_diags)
    print(f"Rapports urologiques retenus : {len(out)} / {len(sample_reports)}")
    print(out[["report_id", "subject_id", "hadm_id", "text"]])