# Backend API et dashboard (Membre 3)

API FastAPI qui expose le modèle final du Membre 2 (LOF v1.0.0) et les données
Snowflake (couche Gold du Membre 1, résultats de détection du Membre 2), et
dashboard Streamlit + Plotly qui consomme cette API.

```
Snowflake GOLD.ENERGY_FEATURES ─┐
Snowflake ML.ANOMALY_RESULTS ───┼─> FastAPI (backend/) ──> Streamlit (dashboard/)
ml/models/anomaly_pipeline.joblib┘
```

## Installation

Depuis la racine du dépôt, en Python 3.11 :

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env   # puis remplir les accès Snowflake
```

## Lancement

```bash
# 1. API (documentation interactive : http://localhost:8000/docs)
uvicorn backend.main:app --reload

# 2. Dashboard, dans un autre terminal (http://localhost:8501)
streamlit run dashboard/app.py
```

Les résultats d'anomalies doivent avoir été écrits au préalable par le pipeline
du Membre 2 : `python -m ml.src.pipeline --write`.

## Endpoints

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | État de l'API et du modèle (`?check_snowflake=true` teste aussi Snowflake) |
| GET | `/model/info` | Manifest du modèle final (seuil, variables, métriques de test) |
| GET | `/model/experiments` | Runs MLflow exportés (`?stage=baseline_comparison`, …) |
| POST | `/predict` | Score d'anomalie pour 1 à 5000 fenêtres de 10 minutes |
| GET | `/consumption` | Consommation Gold (`start`, `end`, `granularity=10min/hour/day`, `limit`) |
| GET | `/anomalies` | Historique des détections (`start`, `end`, `data_split`, `model_version`, `only_anomalies`, `limit`) |
| GET | `/anomalies/summary` | Volume et taux d'alerte par split et version |
| GET | `/anomalies/daily` | Nombre d'anomalies par jour |

Exemple de prédiction :

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "observations": [{
    "WINDOW_START": "2010-11-26T20:50:00",
    "AVG_ACTIVE_POWER": 1.1, "MAX_ACTIVE_POWER": 1.4, "MIN_ACTIVE_POWER": 0.9,
    "STD_ACTIVE_POWER": 0.15, "AVG_REACTIVE_POWER": 0.12, "AVG_VOLTAGE": 240.8,
    "AVG_INTENSITY": 4.6, "AVG_SUB_METERING_1": 1.1, "AVG_SUB_METERING_2": 1.3,
    "AVG_SUB_METERING_3": 6.4
  }]
}'
```

La prédiction réutilise `ml.src.predict` (validation de l'artefact, seuil calibré),
donc l'API et le pipeline batch donnent exactement les mêmes scores.

## Dashboard

- **Vue d'ensemble** : indicateurs clés, courbe de consommation avec les anomalies, répartition par sous-compteur
- **Anomalies** : synthèse par split, anomalies par jour et par heure, distribution des scores avec le seuil, top 100 et export CSV
- **Modèle** : métriques de test du modèle final et comparaison Isolation Forest / LOF / Z-score depuis MLflow
- **Prédiction** : formulaire pour une fenêtre, ou import d'un CSV

## Tests

```bash
pytest backend/tests -q
```

Les tests utilisent une connexion Snowflake et un modèle simulés : ils tournent
sans accès réseau ni identifiants, et vérifient les requêtes SQL (paramètres liés,
limites), les erreurs (Snowflake indisponible, modèle absent) et la prédiction.
