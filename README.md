# ShopMind AI

## Travaux du membre B — PostgreSQL et prédiction du churn

Ce dépôt contient l'ingénierie de la base de données relationnelle (**PostgreSQL**) et le modèle de prédiction du désengagement client (**Churn**) réalisés dans le cadre du projet **ShopMind AI**.

### Structure du dépôt
* `sql/` : Scripts de création des schémas (`staging_b` et `shopmind_b`), nettoyage des données et 5 requêtes analytiques (`JOIN` / `GROUP BY`).
* `scripts/` : Script Python d'ingestion des données brutes vers PostgreSQL (`charger_staging.py`).
* `notebooks/churn.ipynb` : Entraînement des modèles de classification (`Random Forest`, `Gradient Boosting`, `Logistic Regression`) et fonction `predict_churn(client_id)`.
* `rapport/` : Rapport complet du Membre B et bilan quantitatif avant/après nettoyage (`.docx`).
* `captures_ecran/` : Diagramme ER DBeaver, résultats des requêtes SQL et métriques du modèle.

### Résultats clés
* **Données nettoyées (`shopmind_b`) :** `350` clients, `3 958` produits, `19 960` commandes valides et `530 100` lignes de vente propres (sur `541 909` lignes brutes).
* **Modèle retenu (`Random Forest`) :** `Accuracy = 0.977` | `Precision = 0.941` | `Recall = 1.000` | `F1-Score = 0.970` | `ROC-AUC = 0.998`.

### Installation et exécution rapide
1. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

## Système de recommandation — Membre C

### Travaux du membre C — Recommandation de produits

Le membre C a construit le système de recommandation, depuis les vues PostgreSQL jusqu’aux fonctions Python prêtes à être appelées par le membre D.

| Phase | Travail réalisé | Où reprendre |
|---|---|---|
| 3 — Données SQL | Vues pour relier les commandes aux identifiants clients du staging et sélectionner les produits et interactions d’achat. Prototype Top 5 en terminal. | [Vues SQL](vues_recommandation.sql), [requête d’historique](historique_achats.sql), [prototype](charger_historique.py) |
| 4 — Analyse exploratoire | Contrôle des données, analyse des comportements d’achat, de la popularité, des couples client–produit et des historiques courts. | [Notebook EDA](eda_recommandation.ipynb) |
| 5 — Préparation | Découpage chronologique Train, Validation et Test par jour, avec contrôle des fuites de données. Construction d’une matrice creuse binaire à partir du Train. | [Notebook de recommandation](recommandation.ipynb) |
| 6 à 8 — Modèles et Cold Start | Similarité par description (TF-IDF), filtrage collaboratif par produit et recommandations par popularité pour les clients inconnus ou avec peu d’achats. | Phases 6 à 8 du notebook de recommandation |
| 9 et 10 — Hybride et évaluation | Comparaison de cinq pondérations sur Validation, puis évaluation de quatre méthodes sur le même groupe de clients Test. | Phases 9 et 10 du notebook de recommandation |
| 11 — Finalisation | Génération du bundle de modèles, fonctions `produits_similaires()` et `recommander()`, et tests automatisés d’inférence et de sérialisation. | [Module Python](reco.py), [tests](test_reco.py), guide d’intégration ci-dessous |

La vue `shopmind_c.v_clients_commandes` retrouve le `CustomerID` d’origine dans `staging_b.commande_raw` à partir du numéro de commande. Elle retire les suffixes décimaux composés de zéros et garde les commandes associées à un seul identifiant client valide. `shopmind_c.v_interactions` et `shopmind_c.v_produits` exposent ensuite les achats et le catalogue pour l’analyse et la recommandation. Les identifiants sont conservés en texte. Le découpage chronologique garde toutes les commandes d’un même jour dans un seul ensemble. [Définition des vues](vues_recommandation.sql)

#### Résultats de la recommandation

Sur Validation, **α = 0,75** a été retenu (75 % collaboratif, 25 % texte), avec un NDCG@5 de **0,081153** et un Recall@5 de **0,028706** sur **742 clients**. La comparaison finale de la Phase 10 porte sur **721 clients Test admissibles**.

| Modèle | Precision@5 | Recall@5 | NDCG@5 |
|---|---:|---:|---:|
| Popularité | 0,029681 | 0,009698 | 0,029457 |
| Contenu personnalisé | 0,051872 | 0,025853 | 0,062428 |
| Collaboratif | 0,052427 | 0,019650 | 0,057012 |
| Hybride | 0,059639 | 0,025583 | 0,064788 |

L’hybride est en tête en précision et en NDCG. Le contenu personnalisé obtient le meilleur rappel. Ces mesures précèdent le réentraînement de déploiement.

#### Reprise par le membre D

Le bundle de déploiement a été généré à partir de **396 258 lignes d’achat**, issues de **18 402 commandes**, soit **4 334 clients**, **3 658 produits achetés** et **266 158 couples client–produit**. Son rechargement, l’inférence et la sérialisation JSON ont été vérifiés localement avec `reco.py verifier`.

Pour intégrer la recommandation, utiliser les deux fonctions de `reco.py` et transmettre le `CustomerID` des commandes ou le `StockCode` comme texte. Il reste à confirmer avec le membre D le référentiel d’identifiants de ses routes et le contrat JSON. Le guide suivant donne les commandes et un exemple FastAPI.

### Recommandation ShopMind — intégration membre D

#### Générer et vérifier les artefacts

Placer le fichier à **`modeles/recommandation/reco-v1.joblib`**, sous le répertoire qui contient `reco.py`. Le module résout ce chemin depuis son propre emplacement. La règle `/modeles/recommandation/` dans [`.gitignore`](.gitignore) exclut le dossier de Git. Après avoir cloné le dépôt, le membre D a deux possibilités :

- Récupérer un bundle déjà généré auprès du membre C, puis le placer au chemin ci-dessus. Le canal de transfert est **à confirmer** avec l’équipe. Le fichier contient des historiques clients.
- Régénérer le bundle avec la commande `generer`. Cette option exige PostgreSQL accessible avec les vues et les droits de lecture décrits ci-dessous.

Les commandes ci-dessous s’exécutent depuis la racine du dépôt, sous PowerShell, avec l’environnement Python `.venv_shopmind` et les dépendances de [`requirements.txt`](requirements.txt). Pour un bundle récupéré, installer les dépendances puis lancer `verifier` sans passer par `generer`. La version de scikit-learn doit correspondre à celle du bundle. L’inférence et les tests peuvent s’exécuter sans connexion à PostgreSQL.

```powershell
.\.venv_shopmind\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv_shopmind\Scripts\python.exe .\reco.py generer
.\.venv_shopmind\Scripts\python.exe .\reco.py verifier
.\.venv_shopmind\Scripts\python.exe -m pytest -q .\test_reco.py
```

La génération lit `shopmind_c.v_interactions` et `shopmind_c.v_produits` sur `localhost:5433/shopmind_restaure` dans un même instantané PostgreSQL en lecture seule. La table `shopmind_b.commande` fournit les dates de couverture. Le mot de passe est saisi dans l’invite masquée ou fourni par `SHOPMIND_DB_PASSWORD` ou `PGPASSWORD`. Le rôle PostgreSQL est défini par `PGUSER` (par défaut `postgres`).

En l’absence de coupure de déploiement fixée, le modèle est réentraîné sur **toutes les interactions disponibles dans la vue validée**, y compris les périodes Train, Validation et Test de l’évaluation. Il conserve **α = 0,75**, le seuil de **deux commandes ou deux produits distincts au maximum** et le **Top 5** par défaut. Les résultats pré-réentraînement restent dans `recommandation.ipynb`. Sur les 721 clients Test admissibles de la Phase 10, l’hybride a obtenu une Precision@5 de 0,059639, un Recall@5 de 0,025583 et un NDCG@5 de 0,064788. Ces métriques décrivent la version évaluée avant le réentraînement.

Le fichier `modeles/recommandation/reco-v1.joblib` regroupe la matrice creuse des achats, les profils collaboratifs, les deux index et vectoriseurs TF-IDF, les correspondances, les libellés, les historiques binaires et les compteurs de commandes, le classement populaire et les métadonnées. Celles-ci indiquent notamment les sources, la couverture, les volumes, les dimensions et les versions des bibliothèques. Le bundle est publié d’un seul bloc, puis chargé au premier appel, une fois par processus. Après une nouvelle génération, redémarrer les processus d’API. Générer et vérifier avec l’environnement utilisé par l’API. Le bundle contient des historiques clients, reste local et est exclu de Git.

`verifier` charge le bundle dans un processus neuf et vérifie l’inférence et la sérialisation. Les tests pytest couvrent notamment les identifiants, le classement, l’exclusion des achats, le complément populaire et le JSON. Un test supplémentaire charge le bundle ShopMind dans un nouveau processus s’il est présent. [Tests de recommandation](test_reco.py)

#### Appeler les fonctions et lire les réponses

Les signatures publiques sont `produits_similaires(produit_id, n=5)` et `recommander(client_id, n=5)`. Passer le code produit `StockCode` ou l’identifiant transactionnel `CustomerID` comme une chaîne. Le paramètre `n` est un entier strictement positif.

```python
from reco import produits_similaires, recommander

voisins = produits_similaires("85123A", n=1)
suggestions = recommander("CLIENT_FICTIF", n=1)  # identifiant fictif, absent des achats
```

Chaque fonction renvoie sa propre liste JSON. Les sorties ci-dessous ont été vérifiées avec le bundle local. `CLIENT_FICTIF` est un identifiant fictif et l’appel déclenche le classement par popularité.

`produits_similaires("85123A", n=1)`

```json
[
  {
    "code_produit": "21814",
    "nom_produit": "HEART T-LIGHT HOLDER",
    "score_similarite": 0.7355213165283203
  }
]
```

`recommander("CLIENT_FICTIF", n=1)`

```json
[
  {
    "rang_final": 1,
    "code_produit": "22423",
    "nom_produit": "REGENCY CAKESTAND 3 TIER",
    "methode": "Popularité — aucun historique",
    "rang_methode": 1,
    "score_hybride": null,
    "nb_clients": 881,
    "nb_commandes": 1703
  }
]
```

- `produits_similaires` renvoie une liste de dictionnaires avec `code_produit`, `nom_produit` et `score_similarite`. La liste est vide si le code est inconnu, si la description est inexploitable ou si aucun voisin n’a un score positif.
- `recommander` renvoie une liste de dictionnaires avec `rang_final`, `code_produit`, `nom_produit`, `methode`, `rang_methode`, `score_hybride`, `nb_clients` et `nb_commandes`. Un client inconnu reçoit les produits populaires. Un client à historique limité reçoit la popularité après exclusion de ses achats. Pour les autres clients, la popularité complète le classement hybride si nécessaire. Une liste vide signifie qu’aucun produit admissible n’est disponible.
- Les réponses contiennent des types JSON natifs. Un libellé ou une mesure sans valeur devient `null`. Un identifiant vide ou non textuel, ou un `n` qui n’est pas un entier strictement positif, déclenche `ValueError`. Un artefact absent, illisible ou incompatible déclenche `ArtefactsRecoError`. L’import ne se connecte pas à PostgreSQL.

Exemple pour le code d’une route FastAPI gérée par le membre D :

```python
from fastapi import HTTPException
from reco import ArtefactsRecoError, recommander

def recommandations_client(client_id: str, n: int = 5):
    try:
        return recommander(client_id, n=n)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ArtefactsRecoError as exc:
        raise HTTPException(status_code=503, detail="Recommandations indisponibles.") from exc
```

#### Identifiants et contrat à confirmer

Les codes produit viennent de `StockCode` et gardent leur casse, leurs lettres et leurs zéros initiaux. Les identifiants clients viennent du `CustomerID` transactionnel dans le staging. Les suffixes décimaux composés uniquement de zéros sont retirés. Par exemple, l’identifiant fictif `"000001.0"` devient `"000001"`, avec ses zéros initiaux. Les deux fonctions retirent les espaces autour de l’identifiant.

Le notebook de segmentation du membre A utilise aussi le `CustomerID` de `commande.csv`. Son interface convertit cet ID en entier. Pour conserver les zéros initiaux, transmettre à la recommandation l’identifiant texte d’origine. Le `Customer ID` des 350 profils du fichier client et les `ProductId` du catalogue externe sont d’autres référentiels, comme l’indique le rapport du projet. Une correspondance vérifiée est nécessaire pour les utiliser ici.

Le dépôt ne contient pas de contrat FastAPI du membre D. Avant de raccorder les fonctions, vérifier le chargement du bundle avec le même interpréteur que l’API, puis tester un produit inconnu (`[]`), un client inconnu (popularité), un `n` invalide et une réponse avec des champs `null`. L’exemple FastAPI propose de traduire les erreurs d’entrée en HTTP 422 et les erreurs d’artefact en HTTP 503.

**À confirmer avec le membre D** : noms et méthodes HTTP des routes, emplacement des identifiants et de `n` dans la requête, référentiel des identifiants reçus, liste JSON directe ou enveloppe de réponse, et convention HTTP pour les listes vides et les erreurs.
