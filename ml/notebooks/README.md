# SmartEnergy Monitor — Machine Learning & MLOps

## 1. Objectif

Ce module assure la détection non supervisée des anomalies de consommation électrique à partir de fenêtres temporelles de 10 minutes.

Il couvre l'analyse exploratoire, le prétraitement, la sélection des variables, la comparaison des modèles, l'évaluation, la traçabilité des expérimentations et l'intégration avec Snowflake.

## 2. Architecture du module

```text
ml/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_experiments.ipynb
│   ├── 04_model_evaluation.ipynb
│   └── 05_integration_validation.ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── models.py
│   ├── train.py
│   ├── synthetic_anomalies.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── snowflake_writer.py
│   └── pipeline.py
├── models/
│   ├── anomaly_pipeline.joblib
│   └── model_manifest.json
├── reports/
│   ├── mlflow_experiments.csv
│   └── environment.txt
├── tests/
├── requirements.txt
└── README.md
```

## 3. Données

Source : UCI Individual Household Electric Power Consumption.

Les données sont préparées par le pipeline Data Engineering et accessibles depuis la vue :

`SMARTENERGY_DB.ML.ENERGY_TRAINING_DATASET`

- Granularité : 10 minutes.
- Observations disponibles : 204 950.
- Fenêtres complètes retenues : 204 864.
- Fenêtres incomplètes exclues : 86.
- Séparation chronologique : 70 % / 15 % / 15 %.

| Ensemble | Observations |
|---|---:|
| Entraînement | 143 404 |
| Validation | 30 730 |
| Test | 30 730 |

## 4. Méthodologie

Trois approches de détection ont été étudiées :

- Isolation Forest.
- Local Outlier Factor (LOF).
- Z-score.

Quatre configurations de variables ont été comparées, avec et sans variables temporelles.

En l'absence d'annotations réelles, l'évaluation repose sur l'injection contrôlée d'anomalies synthétiques dans les ensembles de validation et de test.

Le modèle final a été sélectionné sur les performances de validation, puis évalué sur l'ensemble de test.

## 5. Modèle final

| Paramètre | Valeur |
|---|---|
| Algorithme | Local Outlier Factor |
| Version | 1.0.0 |
| Configuration | full |
| Nombre de variables | 10 |
| Normalisation | StandardScaler |
| n_neighbors | 50 |
| metric | manhattan |
| novelty | True |
| Seuil calibré | 1.7285070033530274 |
| Taux d'alerte cible sur validation | 1 % |

Le score d'anomalie correspond à l'opposé de `score_samples()`.

Une observation est considérée comme anormale lorsque son score est strictement supérieur au seuil calibré.

## 6. Performances

Résultats moyens sur cinq expérimentations avec anomalies synthétiques dans l'ensemble de test.

| Métrique | Moyenne | Écart-type |
|---|---:|---:|
| Precision | 0.7490 | 0.0039 |
| Recall | 0.6533 | 0.0134 |
| F1-score | 0.6978 | 0.0090 |
| ROC-AUC | 0.9592 | 0.0034 |
| Average Precision | 0.7653 | 0.0095 |

Ces performances concernent des anomalies synthétiques et ne constituent pas une mesure de performance sur des anomalies réelles annotées.

### Résultats sur les données historiques originales

| Ensemble | Observations | Alertes | Taux d'alerte |
|---|---:|---:|---:|
| Validation | 30 730 | 308 | 1.0023 % |
| Test | 30 730 | 353 | 1.1487 % |
| Total | 61 460 | 661 | 1.0755 % |

## 7. Installation

Version Python utilisée : 3.11.9.

Depuis la racine du projet, dans PowerShell :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r ml/requirements.txt
```

Pour accéder à Snowflake, configurer le fichier `.env` à la racine du projet :

```dotenv
SNOWFLAKE_ACCOUNT=
SNOWFLAKE_USER=
SNOWFLAKE_PASSWORD=
SNOWFLAKE_WAREHOUSE=
SNOWFLAKE_DATABASE=
SNOWFLAKE_SCHEMA=
SNOWFLAKE_ROLE=
```

Les identifiants ne doivent jamais être versionnés dans Git.

## 8. Exécution du pipeline

Simulation sans écriture dans Snowflake :

```powershell
python -m ml.src.pipeline
```

Exécution avec enregistrement des résultats :

```powershell
python -m ml.src.pipeline --write
```

Le pipeline charge le modèle sauvegardé, récupère les données Snowflake, filtre les fenêtres incomplètes, sélectionne les périodes historiques de validation et de test, génère les prédictions et valide les résultats.

Aucun réentraînement n'est effectué.

## 9. Intégration API

Le module `ml.src.predict` constitue le point d'entrée officiel pour l'inférence.

```python
from ml.src.predict import load_model, predict_anomalies

artifact = load_model()

results = predict_anomalies(data, artifact)
```

Le modèle doit être chargé une seule fois au démarrage de l'API, puis réutilisé pour les requêtes suivantes.

### Variables d'entrée obligatoires

Toutes les variables doivent être numériques, finies et calculées sur une fenêtre complète de 10 minutes.

| Variable | Unité |
|---|---|
| AVG_ACTIVE_POWER | kW |
| MAX_ACTIVE_POWER | kW |
| MIN_ACTIVE_POWER | kW |
| STD_ACTIVE_POWER | kW |
| AVG_REACTIVE_POWER | kW |
| AVG_VOLTAGE | V |
| AVG_INTENSITY | A |
| AVG_SUB_METERING_1 | Wh |
| AVG_SUB_METERING_2 | Wh |
| AVG_SUB_METERING_3 | Wh |

Les variables sont automatiquement réordonnées selon les métadonnées du modèle.

### Variables de sortie

| Variable | Description |
|---|---|
| ANOMALY_SCORE | Score d'anomalie |
| IS_ANOMALY | Indicateur binaire : 0 ou 1 |
| ANOMALY_THRESHOLD | Seuil de décision |
| MODEL_NAME | Nom du modèle |
| MODEL_VERSION | Version du modèle |

L'indicateur 1 représente une alerte détectée par le modèle, et non une anomalie réelle confirmée.

Ne pas utiliser directement `model.predict()` ni la fonction expérimentale `generate_predictions()` pour l'inférence opérationnelle, car elles ne garantissent pas l'application du seuil calibré.

## 10. Intégration Snowflake

Les prédictions historiques sont disponibles dans :

`SMARTENERGY_DB.ML.ANOMALY_RESULTS`

La table contient les variables électriques, les scores, les indicateurs d'anomalie, les métadonnées du modèle, l'ensemble de données et la date de prédiction.

Exemple de récupération des alertes :

```sql
SELECT *
FROM SMARTENERGY_DB.ML.ANOMALY_RESULTS
WHERE MODEL_VERSION = '1.0.0'
  AND IS_ANOMALY = TRUE
ORDER BY WINDOW_START DESC;
```

L'écriture repose sur une opération MERGE utilisant WINDOW_START et MODEL_VERSION comme clé logique.

## 11. MLOps et traçabilité

MLflow est utilisé pour suivre les expérimentations, les hyperparamètres, les métriques et les artefacts.

Les éléments portables sont disponibles dans :

- `models/model_manifest.json` : métadonnées et empreinte SHA-256 du modèle.
- `reports/mlflow_experiments.csv` : historique des expérimentations.
- `reports/environment.txt` : versions des dépendances installées.

La base MLflow locale et ses artefacts ne sont pas versionnés.

Si la base locale est disponible, l'interface MLflow peut être lancée avec :

```powershell
mlflow ui --backend-store-uri sqlite:///ml/mlflow.db --port 5000
```

## 12. Tests automatisés

```powershell
python -m pytest ml/tests -v
```

Résultat de validation : 51 tests réussis.

Les tests couvrent le prétraitement, les configurations de variables, la prédiction, le chargement du modèle, le seuil calibré, la validation des résultats et la logique d'export Snowflake simulée.

Le pipeline historique a également été exécuté avec succès en lecture seule, reproduisant les 61 460 prédictions et les 661 alertes attendues.

## 13. Limites et perspectives

- Absence d'annotations réelles des anomalies.
- Données issues d'un seul foyer.
- Évaluation dépendante des scénarios synthétiques retenus.
- Absence de snapshot immuable des données d'entraînement.
- Suivi MLflow local, sans Model Registry centralisé.
- Pipeline autonome limité aux périodes historiques du modèle v1.0.0.
- Surveillance continue, détection de dérive et réentraînement automatique non implémentés.
- Les tests simulés ne remplacent pas une validation complète de l'intégration en production.

## 14. Statut

Le module Machine Learning & MLOps est entraîné, évalué, testé et prêt à être intégré dans l'API et le dashboard SmartEnergy Monitor.