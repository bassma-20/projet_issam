"""Entraînement et inférence des recommandations ShopMind."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from getpass import getpass
import json
from numbers import Integral
import os
from pathlib import Path
import re
import tempfile
from threading import Lock

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


VERSION_ARTEFACTS = 1
ALPHA = 0.75
SEUIL_HISTORIQUE = 2
TOP_N = 5
REGLAGES = {"alpha": ALPHA, "seuil_historique": SEUIL_HISTORIQUE, "top_n": TOP_N}
CHEMIN_ARTEFACTS = (
    Path(__file__).resolve().parent / "modeles" / "recommandation" / f"reco-v{VERSION_ARTEFACTS}.joblib"
)
COMMANDE_GENERATION = r".\.venv_shopmind\Scripts\python.exe .\reco.py generer"
SOURCE = {
    "host": "localhost",
    "port": 5433,
    "dbname": "shopmind_restaure",
    "interactions": "shopmind_c.v_interactions",
    "catalogue": "shopmind_c.v_produits",
}
LIBELLES_GENERIQUES = {
    "produit sans libellé", "produit sans libelle", "sans libellé", "sans libelle",
    "sans description", "description manquante", "non renseigné", "non renseigne",
    "no description", "no product description", "missing description", "no label",
    "not available", "unknown", "none", "null", "n a", "na",
}

_artefacts = None
_verrou_chargement = Lock()


class ArtefactsRecoError(RuntimeError):
    """Bundle de recommandation absent, illisible ou incompatible."""


def _lire_postgresql():
    import psycopg
    from psycopg import IsolationLevel

    with psycopg.connect(
        host=SOURCE["host"],
        port=SOURCE["port"],
        dbname=SOURCE["dbname"],
        user=os.getenv("PGUSER") or "postgres",
        password=os.getenv("SHOPMIND_DB_PASSWORD") or os.getenv("PGPASSWORD") or getpass("Mot de passe PostgreSQL : "),
        connect_timeout=10,
    ) as connexion:
        connexion.read_only = True
        connexion.isolation_level = IsolationLevel.REPEATABLE_READ
        with connexion.cursor() as curseur:
            curseur.execute("SHOW transaction_read_only")
            if curseur.fetchone()[0] != "on":
                raise RuntimeError("La transaction PostgreSQL doit être en lecture seule.")

            curseur.execute("SELECT code_produit::text, nom_produit FROM shopmind_c.v_produits")
            catalogue = pd.DataFrame.from_records(curseur.fetchall(), columns=["code_produit", "nom_produit"])

            curseur.execute("SELECT COUNT(*) FROM shopmind_c.v_interactions")
            nb_lignes = curseur.fetchone()[0]
            curseur.execute("""
                SELECT i.ligne_id::text, i.id_client::text, i.invoice_no::text,
                       i.code_produit::text, c.invoice_date::date
                FROM shopmind_c.v_interactions AS i
                LEFT JOIN shopmind_b.commande AS c ON c.invoice_no = i.invoice_no
            """)
            achats = pd.DataFrame.from_records(
                curseur.fetchall(), columns=["ligne_id", "id_client", "invoice_no", "code_produit", "date_commande"]
            )
    if len(achats) != nb_lignes or not achats["ligne_id"].is_unique:
        raise ValueError("La jointure avec les dates n’a pas préservé les lignes de v_interactions.")
    return achats, catalogue


def _verifier_cles(table, colonnes):
    for nom in colonnes:
        if not table[nom].map(lambda code: isinstance(code, str) and bool(code) and code == code.strip()).all():
            raise ValueError(f"La colonne {nom} doit contenir des clés texte renseignées et sans espaces autour.")


def _construire_index_texte(descriptions):
    vectoriseur = TfidfVectorizer(
        ngram_range=(1, 2), min_df=1, lowercase=False, token_pattern=r"(?u)\b\w+\b", norm="l2", dtype=np.float32,
    )
    if descriptions.empty:
        matrice = sparse.csr_matrix((0, 0), dtype=np.float32)
    else:
        matrice = vectoriseur.fit_transform(descriptions).tocsr()
    non_vides = matrice.getnnz(axis=1) > 0
    codes = tuple(descriptions.index[non_vides])
    return {
        "vectoriseur": vectoriseur, "matrice": matrice[non_vides],
        "codes": codes, "ligne_par_code": {code: i for i, code in enumerate(codes)},
    }


def _construire_artefacts(achats, catalogue):
    if achats.empty or catalogue.empty:
        raise ValueError("Les achats et le catalogue doivent contenir des données.")
    _verifier_cles(achats, ["ligne_id", "id_client", "invoice_no", "code_produit"])
    _verifier_cles(catalogue, ["code_produit"])
    if not achats["ligne_id"].is_unique or not catalogue["code_produit"].is_unique:
        raise ValueError("Les identifiants de ligne et les codes du catalogue doivent être uniques.")
    if not achats["id_client"].str.fullmatch(r"[0-9]+").all():
        raise ValueError("Les identifiants clients doivent provenir du CustomerID normalisé du staging.")

    clients = tuple(sorted(achats["id_client"].unique()))
    produits = tuple(sorted(achats["code_produit"].unique()))
    client_vers_ligne = {code: i for i, code in enumerate(clients)}
    produit_vers_colonne = {code: i for i, code in enumerate(produits)}
    noms = catalogue.set_index("code_produit")["nom_produit"].sort_index().astype("string")
    if not set(produits).issubset(noms.index):
        raise ValueError("Tous les produits achetés doivent être présents dans le catalogue.")
    libelles = {code: None if pd.isna(nom) else str(nom) for code, nom in noms.items()}

    couples = achats[["id_client", "code_produit"]].drop_duplicates()
    matrice_achats = sparse.csr_matrix(
        (
            np.ones(len(couples), dtype=np.uint8),
            (couples["id_client"].map(client_vers_ligne), couples["code_produit"].map(produit_vers_colonne)),
        ),
        shape=(len(clients), len(produits)),
    )
    profils = matrice_achats.T.tocsr()
    normes = np.sqrt(profils.getnnz(axis=1).astype(np.float64))
    profils_collaboratifs = profils.multiply((1 / normes)[:, None]).tocsr()
    commandes_par_client = achats.groupby("id_client")["invoice_no"].nunique().reindex(clients).to_numpy(dtype=np.int64)

    popularite = (
        achats.groupby("code_produit", as_index=False)
        .agg(nb_clients=("id_client", "nunique"), nb_commandes=("invoice_no", "nunique"))
        .sort_values(["nb_clients", "nb_commandes", "code_produit"], ascending=[False, False, True])
    )
    classement_populaire = tuple(
        (code, int(nb_clients), int(nb_commandes)) for code, nb_clients, nb_commandes in popularite.itertuples(index=False)
    )
    descriptions = noms.str.normalize("NFKC").str.casefold().str.replace(r"[\W_]+", " ", regex=True).str.strip().dropna()
    descriptions = descriptions.loc[descriptions.ne("") & ~descriptions.isin(LIBELLES_GENERIQUES)]
    texte_catalogue = _construire_index_texte(descriptions)
    texte_personnalise = _construire_index_texte(descriptions.reindex(produits).dropna())
    colonnes_texte = np.array([produit_vers_colonne[code] for code in texte_personnalise["codes"]], dtype=np.intp)
    ligne_texte_par_colonne = np.full(len(produits), -1, dtype=np.intp)
    ligne_texte_par_colonne[colonnes_texte] = np.arange(len(colonnes_texte))

    dates = pd.to_datetime(achats["date_commande"])
    metadonnees = {
        "version": VERSION_ARTEFACTS,
        "cree_utc": datetime.now(timezone.utc).isoformat(),
        "source": dict(SOURCE),
        "couverture": {
            "perimetre": "Toutes les interactions de la vue validée, sans coupure de déploiement",
            "premiere_date": None if dates.isna().all() else dates.min().date().isoformat(),
            "derniere_date": None if dates.isna().all() else dates.max().date().isoformat(),
            "lignes_sans_date": int(dates.isna().sum()),
        },
        "volumes": {
            "lignes_achat": len(achats), "commandes": int(achats["invoice_no"].nunique()),
            "clients": len(clients), "produits_apprentissage": len(produits),
            "produits_catalogue": len(libelles), "couples_client_produit": int(matrice_achats.nnz),
        },
        "dimensions": {
            "achats": list(matrice_achats.shape), "collaboratif": list(profils_collaboratifs.shape),
            "texte_catalogue": list(texte_catalogue["matrice"].shape),
            "texte_personnalise": list(texte_personnalise["matrice"].shape),
        },
        "reglages": dict(REGLAGES),
        "bibliotheques": {
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
            "numpy": np.__version__, "joblib": joblib.__version__,
        },
    }
    return {
        "metadonnees": metadonnees,
        "clients": clients, "produits": produits, "libelles": libelles,
        "client_vers_ligne": client_vers_ligne, "produit_vers_colonne": produit_vers_colonne,
        "matrice_achats": matrice_achats, "profils_collaboratifs": profils_collaboratifs,
        "commandes_par_client": commandes_par_client, "popularite": classement_populaire,
        "texte_catalogue": texte_catalogue, "texte_personnalise": texte_personnalise,
        "colonnes_texte": colonnes_texte, "ligne_texte_par_colonne": ligne_texte_par_colonne,
    }


def _verifier_artefacts(bundle):
    meta = bundle["metadonnees"]
    if meta["version"] != VERSION_ARTEFACTS or meta["reglages"] != REGLAGES:
        raise ValueError("Version ou réglages du bundle incompatibles.")
    if meta["bibliotheques"]["scikit-learn"] != sklearn.__version__:
        raise ValueError("Version de scikit-learn différente de celle utilisée pour la génération.")

    clients, produits = bundle["clients"], bundle["produits"]
    achats, profils = bundle["matrice_achats"], bundle["profils_collaboratifs"]
    libelles, commandes = bundle["libelles"], bundle["commandes_par_client"]
    if (
        not sparse.isspmatrix_csr(achats) or not sparse.isspmatrix_csr(profils)
        or achats.shape != (len(clients), len(produits)) or profils.shape != achats.shape[::-1]
        or not clients or not produits
        or not achats.has_canonical_format or not np.all(achats.data == 1)
        or achats.nnz != profils.nnz or achats.nnz != meta["volumes"]["couples_client_produit"]
        or commandes.shape != (len(clients),) or np.any(commandes < 1)
    ):
        raise ValueError("Matrices et historiques incompatibles.")
    if (
        clients != tuple(sorted(set(clients))) or produits != tuple(sorted(set(produits)))
        or bundle["client_vers_ligne"] != {code: i for i, code in enumerate(clients)}
        or bundle["produit_vers_colonne"] != {code: j for j, code in enumerate(produits)}
        or not set(produits).issubset(libelles)
        or sorted(code for code, _, _ in bundle["popularite"]) != list(produits)
    ):
        raise ValueError("Les identifiants, les axes et le classement populaire ne concordent pas.")

    support = achats.T.tocsr()
    acheteurs = support.getnnz(axis=1)
    if (
        not np.array_equal(profils.indices, support.indices)
        or not np.array_equal(profils.indptr, support.indptr)
        or not np.all(acheteurs > 0)
        or not np.allclose(profils.data, np.repeat(1 / np.sqrt(acheteurs), acheteurs))
    ):
        raise ValueError("Les profils collaboratifs ne correspondent pas à la matrice d’achats.")
    popularite_attendue = sorted(bundle["popularite"], key=lambda ligne: (-ligne[1], -ligne[2], ligne[0]))
    if list(bundle["popularite"]) != popularite_attendue or any(
        nb_clients != acheteurs[bundle["produit_vers_colonne"][code]] or nb_commandes < 1
        for code, nb_clients, nb_commandes in bundle["popularite"]
    ):
        raise ValueError("Les compteurs ou l’ordre de popularité sont incompatibles.")

    dimensions = {"achats": list(achats.shape), "collaboratif": list(profils.shape)}
    for cle, autorises in (("texte_catalogue", libelles), ("texte_personnalise", bundle["produit_vers_colonne"])):
        index = bundle[cle]
        matrice, codes = index["matrice"], index["codes"]
        if (
            not sparse.isspmatrix_csr(matrice) or matrice.shape[0] != len(codes)
            or matrice.shape[1] != len(getattr(index["vectoriseur"], "vocabulary_", {}))
            or codes != tuple(sorted(set(codes))) or not set(codes).issubset(autorises)
            or index["ligne_par_code"] != {code: i for i, code in enumerate(codes)}
        ):
            raise ValueError(f"Index TF-IDF incompatible : {cle}.")
        dimensions[cle] = list(matrice.shape)
    if dimensions != meta["dimensions"]:
        raise ValueError("Les dimensions enregistrées dans les métadonnées sont incohérentes.")
    colonnes = [bundle["produit_vers_colonne"][code] for code in bundle["texte_personnalise"]["codes"]]
    lignes = np.full(len(produits), -1, dtype=np.intp)
    lignes[colonnes] = np.arange(len(colonnes))
    if not np.array_equal(bundle["colonnes_texte"], colonnes) or not np.array_equal(bundle["ligne_texte_par_colonne"], lignes):
        raise ValueError("Les axes du contenu et du collaboratif ne sont pas alignés.")


def _publier_artefacts(bundle, chemin):
    _verifier_artefacts(bundle)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    descripteur, nom = tempfile.mkstemp(prefix=f".{chemin.stem}-", suffix=".tmp", dir=chemin.parent)
    temporaire = Path(nom)
    try:
        with os.fdopen(descripteur, "wb") as fichier:
            joblib.dump(bundle, fichier, compress=3)
            fichier.flush()
            os.fsync(fichier.fileno())
        os.replace(temporaire, chemin)
    finally:
        temporaire.unlink(missing_ok=True)


def _charger_artefacts():
    global _artefacts
    with _verrou_chargement:
        if _artefacts is None:
            try:
                bundle = joblib.load(CHEMIN_ARTEFACTS)
                _verifier_artefacts(bundle)
            except Exception as exc:
                raise ArtefactsRecoError(
                    f"Artefacts de recommandation absents, illisibles ou incompatibles ({CHEMIN_ARTEFACTS}). "
                    f"Générer avec : {COMMANDE_GENERATION}"
                ) from exc
            _artefacts = bundle
        return _artefacts


def _valider_n(n):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("n doit être un entier strictement positif.")
    return int(n)


def _lire_identifiant(identifiant):
    if not isinstance(identifiant, str) or not identifiant.strip():
        raise ValueError("L’identifiant doit être une chaîne de caractères non vide.")
    return identifiant.strip()


def _classer_scores(codes, indices, scores, n):
    positifs = ((codes[i], float(score)) for i, score in zip(indices, scores) if score > 0)
    return sorted(positifs, key=lambda valeur: (-valeur[1], valeur[0]))[:n]


def produits_similaires(produit_id, n=5):
    """Retourne des voisins textuels JSON. Un code inconnu ou inexploitable donne []."""
    n = _valider_n(n)
    code = _lire_identifiant(produit_id)
    bundle = _charger_artefacts()
    index = bundle["texte_catalogue"]
    ligne = index["ligne_par_code"].get(code)
    if ligne is None:
        return []
    matrice = index["matrice"]
    similarites = cosine_similarity(matrice[ligne], matrice, dense_output=False).tocsr()
    retenus = similarites.indices != ligne
    classement = _classer_scores(
        index["codes"], similarites.indices[retenus], np.minimum(similarites.data[retenus], 1.0), n
    )
    return [
        {"code_produit": voisin, "nom_produit": bundle["libelles"][voisin], "score_similarite": score}
        for voisin, score in classement
    ]


def _classement_hybride(bundle, historique, n):
    produits = bundle["produits"]
    admissibles = np.ones(len(produits), dtype=bool)
    admissibles[historique.indices] = False
    candidats = np.flatnonzero(admissibles)
    profils = bundle["profils_collaboratifs"]
    similarites_cf = ((historique @ profils) @ profils.T).tocsr()
    cf = np.zeros(len(produits))
    cf[similarites_cf.indices] = similarites_cf.data

    cb = np.zeros(len(produits))
    lignes_texte = bundle["ligne_texte_par_colonne"][historique.indices]
    lignes_texte = lignes_texte[lignes_texte >= 0]
    if lignes_texte.size:
        matrice_texte = bundle["texte_personnalise"]["matrice"]
        profil = sparse.csr_matrix(matrice_texte[lignes_texte].mean(axis=0))
        similarites_cb = cosine_similarity(profil, matrice_texte, dense_output=False).tocsr()
        cb[bundle["colonnes_texte"][similarites_cb.indices]] = np.clip(similarites_cb.data, 0, 1)

    scores_cf, scores_cb = cf[candidats], cb[candidats]
    for scores in (scores_cf, scores_cb):
        maximum = scores.max(initial=0.0)
        if maximum > 0:
            scores /= maximum
    return _classer_scores(produits, candidats, ALPHA * scores_cf + (1 - ALPHA) * scores_cb, n)


def _suggestion(bundle, code, methode, rang, *, score=None, nb_clients=None, nb_commandes=None):
    return {
        "code_produit": code, "nom_produit": bundle["libelles"][code],
        "methode": methode, "rang_methode": rang, "score_hybride": score,
        "nb_clients": nb_clients, "nb_commandes": nb_commandes,
    }


def _suggestions_populaires(bundle, n, exclus, methode):
    suggestions = []
    for code, clients, commandes in bundle["popularite"]:
        if code in exclus:
            continue
        suggestions.append(_suggestion(
            bundle, code, methode, len(suggestions) + 1, nb_clients=clients, nb_commandes=commandes
        ))
        if len(suggestions) == n:
            break
    return suggestions


def recommander(client_id, n=5):
    """Retourne jusqu’à n produits avec leur méthode et des champs JSON natifs."""
    n = _valider_n(n)
    code = _lire_identifiant(client_id)
    decimal = re.fullmatch(r"([0-9]+)\.0+", code)
    if decimal:
        code = decimal.group(1)
    bundle = _charger_artefacts()
    ligne = bundle["client_vers_ligne"].get(code)
    suggestions = []
    exclus = set()
    if ligne is None:
        methode = "Popularité — aucun historique"
    else:
        historique = bundle["matrice_achats"].getrow(ligne)
        exclus = {bundle["produits"][i] for i in historique.indices}
        if bundle["commandes_par_client"][ligne] <= SEUIL_HISTORIQUE or historique.nnz <= SEUIL_HISTORIQUE:
            methode = "Popularité — historique limité"
        else:
            classement = _classement_hybride(bundle, historique, n)
            suggestions = [
                _suggestion(bundle, produit, "Hybride", rang, score=score)
                for rang, (produit, score) in enumerate(classement, start=1)
            ]
            exclus.update(produit for produit, _ in classement)
            methode = "Popularité — complément de l’hybride"

    if len(suggestions) < n:
        suggestions.extend(_suggestions_populaires(bundle, n - len(suggestions), exclus, methode))
    return [dict(rang_final=rang, **suggestion) for rang, suggestion in enumerate(suggestions, start=1)]


def _verifier_inference():
    bundle = _charger_artefacts()
    code_produit = next(iter(bundle["texte_catalogue"]["codes"]), next(iter(bundle["libelles"])))
    code_client = bundle["clients"][0]
    for i, code in enumerate(bundle["clients"]):
        if bundle["commandes_par_client"][i] > SEUIL_HISTORIQUE and bundle["matrice_achats"].getrow(i).nnz > SEUIL_HISTORIQUE:
            code_client = code
            break
    voisins = produits_similaires(code_produit)
    suggestions = recommander(code_client)
    populaires = recommander("__CLIENT_INCONNU__")
    codes_voisins = [voisin["code_produit"] for voisin in voisins]
    codes_suggestions = [suggestion["code_produit"] for suggestion in suggestions]
    historique = bundle["matrice_achats"].getrow(bundle["client_vers_ligne"][code_client])
    achats_connus = {bundle["produits"][i] for i in historique.indices}
    populaires_attendus = [code for code, _, _ in bundle["popularite"][:TOP_N]]
    if (
        len(set(codes_voisins)) != len(voisins) or len(voisins) > TOP_N or code_produit in codes_voisins
        or len(set(codes_suggestions)) != len(suggestions) or len(suggestions) > TOP_N
        or not set(codes_suggestions).issubset(bundle["produit_vers_colonne"]) or achats_connus.intersection(codes_suggestions)
        or [ligne["rang_final"] for ligne in suggestions] != list(range(1, len(suggestions) + 1))
        or [ligne["code_produit"] for ligne in populaires] != populaires_attendus
        or any(ligne["methode"] != "Popularité — aucun historique" for ligne in populaires)
    ):
        raise ArtefactsRecoError("Le contrôle d’inférence a échoué.")
    json.dumps([voisins, suggestions, populaires], allow_nan=False)
    return {
        "artefacts": str(CHEMIN_ARTEFACTS), "metadonnees": bundle["metadonnees"],
        "inference": {
            "voisins_textuels": len(voisins), "suggestions_client_connu": len(suggestions),
            "suggestions_client_inconnu": len(populaires), "serialisation_json": "OK",
        },
    }


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commande", choices=("generer", "verifier"))
    args = parser.parse_args()
    try:
        if args.commande == "generer":
            achats, catalogue = _lire_postgresql()
            bundle = _construire_artefacts(achats, catalogue)
            _publier_artefacts(bundle, CHEMIN_ARTEFACTS)
            resultat = {"artefacts": str(CHEMIN_ARTEFACTS), "metadonnees": bundle["metadonnees"]}
        else:
            resultat = _verifier_inference()
    except ArtefactsRecoError as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(resultat, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    _main()
