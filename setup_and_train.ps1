$ErrorActionPreference = "Stop"

Write-Host "=== 1. Creation environnement virtuel & installation dependances ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host "=== 2. Creation des dossiers de sortie ===" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path "data/processed" | Out-Null
New-Item -ItemType Directory -Force -Path "models" | Out-Null

Write-Host "=== 3. Preprocessing & generation du corpus ===" -ForegroundColor Cyan
python src/preprocessing/clean_and_route.py
python src/ner/generate_synthetic_corpus.py
python src/ner/convert_to_bio.py

Write-Host "=== 4. Split train / validation ===" -ForegroundColor Cyan
python src/ner/evaluate_ner.py --mode split

Write-Host "=== 5. Entrainement du modele NER (models/ner-v5) ===" -ForegroundColor Cyan
python src/ner/train_ner.py --output-dir models/ner-v5

Write-Host "=== 6. Evaluation & test d'inference ===" -ForegroundColor Cyan
python src/ner/evaluate_ner.py --mode eval --model-dir models/ner-v5
python src/ner/predict_ner.py --model-dir models/ner-v5

Write-Host "=== Termine ! Le modele est pret dans models/ner-v5 ===" -ForegroundColor Green