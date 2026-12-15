# ShopMind AI — Membre D

L’application Streamlit consulte FastAPI pour afficher les ventes, les profils clients, les fiches produits et les recommandations. Les routes de consultation SQL utilisent PostgreSQL en lecture seule.

## Lancer sur Windows

Depuis la racine de `projet_issam`, avec la base `shopmind_restaure` restaurée sur le port `5432` et l’environnement `.venv_shopmind` déjà créé, installe les dépendances.

```powershell
.\.venv_shopmind\Scripts\python.exe -m pip install -r .\app\requirements.txt
```

Dans un premier terminal PowerShell, saisis le mot de passe PostgreSQL à l’invite. Laisse ce terminal ouvert.

```powershell
$env:SHOPMIND_DB_PASSWORD = [System.Net.NetworkCredential]::new('', (Read-Host 'Mot de passe PostgreSQL' -AsSecureString)).Password
.\.venv_shopmind\Scripts\python.exe -m uvicorn app.api:app
```

Dans un deuxième terminal, toujours à la racine du dépôt, lance l’interface.

```powershell
.\.venv_shopmind\Scripts\python.exe -m streamlit run .\app\interface.py
```

Swagger répond sur [le port 8000](http://127.0.0.1:8000/docs). Streamlit répond par défaut sur [le port 8501](http://127.0.0.1:8501).

## Vérifications

| Route | Exemple | Vérification |
|---|---|---|
| `/kpi/ventes` | Sans paramètre | 302 groupes mois et pays sur la sauvegarde fournie |
| `/produits/top` | Sans paramètre | Cinq références classées par chiffre d’affaires, frais de port compris |
| `/clients/{id}/historique` | `17850` | Première commande `536791` |
| `/clients/{id}/segment` | `12346` | Réguliers |
| `/clients/{id}/churn` | `103` | Probabilité entre 0 et 1 et niveau de risque |
| `/produits/{id}` | `85123A` | 37 952 unités vendues |
| `/clients/{id}/recommandations` | `CLIENT_FICTIF` | Cinq références populaires |
| `/produits/{id}/similaires` | `85123A?n=1` | Un produit similaire |

```powershell
.\.venv_shopmind\Scripts\python.exe -m pytest -q .\tests\test_membre_d.py
```

Pour présenter le résultat, ouvre les quatre pages Streamlit. Sur la page Clients, soumets un identifiant transactionnel (`17850`) et un profil churn (`103`) dans leurs formulaires respectifs. Dans Swagger, teste aussi un produit inconnu, qui renvoie HTTP 404.

## Sources et décisions

- Le fichier `segments_rfm.json` reprend les affectations RFM exportées par le membre A. Les identifiants restent des chaînes de caractères dans l’API.
- Le notebook du membre B fournit l’entraînement du Random Forest. L’API reprend ses variables, son seuil de 30 jours pour la cible, et son découpage stratifié. Elle entraîne le modèle en mémoire à la première demande de churn. Les 350 profils du churn et les clients transactionnels ont des identifiants distincts.
- Le module `reco.py` et l’artefact local `modeles/recommandation/reco-v1.joblib` proviennent du membre C. Le test `python reco.py verifier` doit réussir avec l’environnement de l’API. Le ZIP suppose que l’artefact a déjà été généré pendant les étapes précédentes.
- Les ventes sont agrégées par mois et pays. La sauvegarde ne fournit pas de ville rattachée aux commandes par un identifiant commun. Le Top 5 utilise toutes les références facturées, dont `DOT` pour les frais de port.
- Les avis produits demandent une correspondance vérifiée entre les identifiants du catalogue et ceux du fichier d’avis. La réplication PostgreSQL reste à valider avec le professeur depuis le changement de base.
