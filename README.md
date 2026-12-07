# ShopMind AI — Travaux Membre B (PostgreSQL & Prédiction du Churn)

Ce dépôt contient l'ingénierie de la base de données relationnelle (**PostgreSQL**) et le modèle de prédiction du désengagement client (**Churn**) réalisés dans le cadre du projet **ShopMind AI**.

## Structure du dépôt
* `sql/` : Scripts de création des schémas (`staging_b` et `shopmind_b`), nettoyage des données et 5 requêtes analytiques (`JOIN` / `GROUP BY`).
* `scripts/` : Script Python d'ingestion des données brutes vers PostgreSQL (`charger_staging.py`).
* `notebooks/churn.ipynb` : Entraînement des modèles de classification (`Random Forest`, `Gradient Boosting`, `Logistic Regression`) et fonction `predict_churn(client_id)`.
* `rapport/` : Rapport complet du Membre B et bilan quantitatif avant/après nettoyage (`.docx`).
* `captures_ecran/` : Diagramme ER DBeaver, résultats des requêtes SQL et métriques du modèle.

## Résultats clés
* **Données nettoyées (`shopmind_b`) :** `350` clients, `3 958` produits, `19 960` commandes valides et `530 100` lignes de vente propres (sur `541 909` lignes brutes).
* **Modèle retenu (`Random Forest`) :** `Accuracy = 0.977` | `Precision = 0.941` | `Recall = 1.000` | `F1-Score = 0.970` | `ROC-AUC = 0.998`.

## Installation et exécution rapide
1. Installer les dépendances :
   ```bash
   pip install -r requirements.txt