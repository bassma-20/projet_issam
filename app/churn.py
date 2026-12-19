"""Adaptation du Random Forest du membre B à l'API ShopMind."""

from functools import lru_cache
from typing import Callable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLONNES_NUMERIQUES = [
    "age", "total_spend", "items_purchased", "average_rating", "discount_applied"
]
COLONNES_CATEGORIELLES = ["gender", "city", "membership_type", "satisfaction_level"]
COLONNES_MODELE = COLONNES_NUMERIQUES + COLONNES_CATEGORIELLES
REQUETE_PROFILS = """
    SELECT customer_id, age, total_spend, items_purchased, average_rating,
           discount_applied, gender, city, membership_type, satisfaction_level,
           days_since_last_purchase
    FROM shopmind_b.client
    ORDER BY customer_id
"""


@lru_cache(maxsize=1)
def preparer_churn(lire_postgresql: Callable):
    profils = pd.DataFrame(lire_postgresql(REQUETE_PROFILS))
    if profils.empty:
        raise ValueError("Aucun profil client n’est disponible pour le modèle de churn.")

    profils = profils.set_index("customer_id")
    for colonne in COLONNES_NUMERIQUES + ["days_since_last_purchase"]:
        profils[colonne] = pd.to_numeric(profils[colonne], errors="raise").astype("float64")

    complets = profils.dropna(subset=COLONNES_MODELE + ["days_since_last_purchase"])
    y = complets["days_since_last_purchase"].ge(30).astype(int)
    if y.nunique() != 2 or int(y.value_counts().min()) < 2 or len(y) < 8:
        raise ValueError("Le jeu de profils ne permet pas d’entraîner le modèle de churn.")

    X_train, _, y_train, _ = train_test_split(
        complets[COLONNES_MODELE], y, test_size=0.25, random_state=42, stratify=y
    )
    pretraitement = ColumnTransformer([
        ("num", StandardScaler(), COLONNES_NUMERIQUES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), COLONNES_CATEGORIELLES),
    ])
    modele = Pipeline([
        ("prep", pretraitement),
        ("model", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)),
    ])
    return profils, modele.fit(X_train, y_train)


def predire_churn(client_id: int, lire_postgresql: Callable):
    profils, modele = preparer_churn(lire_postgresql)
    if client_id not in profils.index:
        return None

    client = profils.loc[[client_id]]
    if client[COLONNES_MODELE].isna().any(axis=None):
        raise ValueError("Ce profil client est incomplet.")

    probabilite = float(modele.predict_proba(client[COLONNES_MODELE])[0, 1])
    if probabilite >= 0.70:
        niveau = "Élevé"
    elif probabilite >= 0.40:
        niveau = "Modéré"
    else:
        niveau = "Faible"

    ligne = client.iloc[0]
    jours = ligne["days_since_last_purchase"]
    return {
        "customer_id": client_id,
        "churn_predit": int(probabilite >= 0.50),
        "probabilite_churn": round(probabilite, 4),
        "niveau_risque": niveau,
        "jours_dernier_achat": None if pd.isna(jours) else int(jours),
        "depense_totale": float(ligne["total_spend"]),
        "satisfaction": str(ligne["satisfaction_level"]),
    }
