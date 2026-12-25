# Urology NLP Agent - Analyse Operatoire & Aide a la Decision Clinique

Pipeline NLP bilingue (**FR / EN**) de bout en bout pour l'analyse de comptes-rendus operatoires en urologie : extraction d'entites cliniques (**NER**), construction d'un **graphe patient**, calcul du score de risque operatoire (**OTRS**) et generation d'une **synthese clinique** structuree, le tout expose via **FastAPI** et une interface **Gradio** (theme sombre) conteneurisees avec **Docker Compose**.

## Architecture du Pipeline

Compte-rendu operatoire (FR/EN) -> NER (ner-v5 / XLM-RoBERTa) -> Graphe Patient -> Score OTRS (LOW / MODERATE / HIGH) -> Synthese Clinique (Markdown + JSON)

## Lancement rapide avec Docker Compose

    docker compose up --build -d
    docker compose ps

- Interface Gradio : [http://127.0.0.1:7860](http://127.0.0.1:7860)
- API FastAPI (Swagger) : [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Healthcheck API : [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

Arreter les services :

    docker compose down

Voir les logs :

    docker compose logs -f

## Lancement en local (sans Docker)

1. Installer les dependances runtime :

    pip install -r requirements-runtime.txt

2. Lancer l'API FastAPI :

    uvicorn src.api.main:app --host 127.0.0.1 --port 8000

3. Dans un second terminal, lancer l'interface Gradio :

    python -m src.ui.app

## Exemple d'appel API (POST /analyze)

    curl -X POST "[http://127.0.0.1:8000/analyze](http://127.0.0.1:8000/analyze)" -H "Content-Type: application/json" -d "{\"text\": \"Nephrectomie partielle du rein droit par robot da Vinci, duree operatoire 110 min, pertes sanguines 180 mL, creatinine postoperatoire 12 mg/L, suites simples.\", \"min_confidence\": 0.30, \"include_graph\": true}"

## Structure du depot

- src/ner/ : Extraction d'entites cliniques (ner-v5)
- src/graph/ : Construction du graphe patient
- src/risk/ : Calcul du score OTRS
- src/agent/ : Synthese clinique FR/EN
- src/api/ : API FastAPI (/health, /analyze)
- src/ui/ : Interface Gradio (theme sombre)
- models/ner-v5/ : Poids du modele NER fine-tune
- data/ : Donnees et sorties
- Dockerfile, docker-compose.yml, requirements-runtime.txt, ReadMe.md

> Avertissement clinique : Cet outil est un prototype d'aide a la decision. Toute extraction ou recommandation doit etre validee par un chirurgien urologue referent.
