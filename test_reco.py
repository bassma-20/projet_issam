"""Tests synthétiques sans PostgreSQL et contrôle optionnel du bundle ShopMind."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from inspect import signature
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pandas as pd
import psycopg
import pytest

import reco


CHEMIN_REEL = reco.CHEMIN_ARTEFACTS


@pytest.fixture
def donnees():
    lignes = [
        ("17841", "101", "00A"), ("17841", "102", "B"), ("17841", "103", "C"),
        ("0017841", "201", "E"), ("0017841", "202", "E"), ("0017841", "203", "F"),
        ("02002", "301", "00A"), ("02002", "301", "00A"),
        ("02002", "301", "D02"), ("02002", "301", "D03"),
        ("02003", "401", "E"), ("02003", "401", "F"), ("02003", "401", "G"),
    ]
    achats = pd.DataFrame([
        (str(i), client, commande, produit, date(2025, 1, i))
        for i, (client, commande, produit) in enumerate(lignes, start=1)
    ], columns=["ligne_id", "id_client", "invoice_no", "code_produit", "date_commande"])
    catalogue = pd.DataFrame([
        ("00A", "  Ceramic, RED mug  "), ("B", "Ivory Bowl"), ("C", "Wooden Tray"),
        ("D02", "Ceramic red mug"), ("D03", "Ceramic red mug"), ("E", "Lemon Spoon"),
        ("F", "Pear Spoon"), ("G", None), ("Z9", "ceramic RED MUG"),
        ("Z0", "Produit sans libellé"), ("Z1", "  !? _ "),
    ], columns=["code_produit", "nom_produit"])
    return achats, catalogue


@pytest.fixture
def bundle(tmp_path, monkeypatch, donnees):
    modele = reco._construire_artefacts(*donnees)
    chemin = tmp_path / "reco-test.joblib"
    reco._publier_artefacts(modele, chemin)
    monkeypatch.setattr(reco, "CHEMIN_ARTEFACTS", chemin)
    monkeypatch.setattr(reco, "_artefacts", None)
    return modele, chemin


def _codes(resultats):
    return [ligne["code_produit"] for ligne in resultats]


def test_signatures_et_import_sans_postgresql(tmp_path):
    assert str(signature(reco.produits_similaires)) == "(produit_id, n=5)"
    assert str(signature(reco.recommander)) == "(client_id, n=5)"
    script = """
import sys
import getpass
import joblib
from unittest.mock import Mock
sys.path.insert(0, sys.argv[1])
sys.modules['psycopg'] = None
getpass.getpass = Mock(side_effect=AssertionError('invite inattendue'))
joblib.load = Mock(side_effect=AssertionError('chargement inattendu'))
import reco
assert reco._artefacts is None
assert reco.CHEMIN_ARTEFACTS.parent.parent.parent == reco.Path(reco.__file__).resolve().parent
"""
    subprocess.run(
        [sys.executable, "-c", script, str(Path(reco.__file__).resolve().parent)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )


def test_metadonnees_et_périmètres(bundle):
    modele, _ = bundle
    metadata = modele["metadonnees"]
    assert metadata["volumes"] == {
        "lignes_achat": 13, "commandes": 8, "clients": 4, "produits_apprentissage": 8,
        "produits_catalogue": 11, "couples_client_produit": 11,
    }
    assert metadata["dimensions"]["achats"] == [4, 8]
    assert metadata["couverture"]["premiere_date"] == "2025-01-01"
    assert metadata["couverture"]["derniere_date"] == "2025-01-13"
    assert metadata["reglages"] == {"alpha": 0.75, "seuil_historique": 2, "top_n": 5}
    assert "Z9" in modele["texte_catalogue"]["codes"] and "Z9" not in modele["texte_personnalise"]["codes"]
    assert not {"Z0", "Z1", "G"} & set(modele["texte_catalogue"]["codes"])


def test_voisins_textuels_et_ex_aequo(bundle):
    resultats = reco.produits_similaires("  00A  ")
    assert _codes(resultats) == ["D02", "D03", "Z9"]
    assert all(set(row) == {"code_produit", "nom_produit", "score_similarite"} for row in resultats)
    assert all(0 < ligne["score_similarite"] <= 1 for ligne in resultats)
    assert resultats[0]["score_similarite"] == pytest.approx(1)
    assert reco.produits_similaires("00A", n=2) == resultats[:2]
    assert reco.produits_similaires("A") == []


@pytest.mark.parametrize("produit_id", ["absent", "Z0", "Z1", "G"])
def test_produit_absent_ou_description_inexploitable(bundle, produit_id):
    assert reco.produits_similaires(produit_id) == []


def test_client_inconnu_et_ordre_populaire(bundle):
    resultats = reco.recommander("inconnu", n=3)
    assert _codes(resultats) == ["E", "00A", "F"]
    assert [(r["nb_clients"], r["nb_commandes"]) for r in resultats] == [(2, 3), (2, 2), (2, 2)]
    assert {r["methode"] for r in resultats} == {"Popularité — aucun historique"}
    assert all(r["score_hybride"] is None for r in resultats)


@pytest.mark.parametrize(("code", "achats"), [("0017841", {"E", "F"}), ("02002", {"00A", "D02", "D03"})])
def test_historique_limite_sur_chaque_critère(bundle, code, achats):
    resultats = reco.recommander(code, n=50)
    assert len(resultats) == 8 - len(achats)
    assert not achats & set(_codes(resultats))
    assert {r["methode"] for r in resultats} == {"Popularité — historique limité"}


def test_hybride_et_complement(bundle):
    resultats = reco.recommander("17841")
    assert _codes(resultats) == ["D02", "D03", "E", "F", "G"]
    assert len(resultats) == len(set(_codes(resultats))) == 5
    assert not {"00A", "B", "C", "Z9"} & set(_codes(resultats))
    assert [r["rang_final"] for r in resultats] == [1, 2, 3, 4, 5]
    assert [r["rang_methode"] for r in resultats] == [1, 2, 1, 2, 3]
    assert [r["methode"] for r in resultats] == ["Hybride"] * 2 + ["Popularité — complément de l’hybride"] * 3
    assert [r["score_hybride"] for r in resultats[:2]] == pytest.approx([1, 1])
    assert all(r["nb_clients"] is None and r["nb_commandes"] is None for r in resultats[:2])
    assert all(r["score_hybride"] is None for r in resultats[2:])
    assert resultats[-1]["nom_produit"] is None
    assert reco.recommander("17841", n=np.int64(2)) == resultats[:2]
    assert reco.recommander(" 17841.0 ") == resultats
    assert reco.recommander("0017841.00") == reco.recommander("0017841")
    assert reco.recommander("0017841") != resultats


def test_normalisation_hybride_ponderee(donnees, monkeypatch):
    achats, catalogue = donnees
    catalogue.loc[catalogue["code_produit"].eq("D03"), "nom_produit"] = "Lemon Spoon"
    catalogue.loc[catalogue["code_produit"].eq("E"), "nom_produit"] = "Ceramic red mug"
    modele = reco._construire_artefacts(achats, catalogue)
    monkeypatch.setattr(reco, "_artefacts", modele)
    resultats = reco.recommander("17841", n=3)
    assert _codes(resultats) == ["D02", "D03", "E"]
    assert [r["score_hybride"] for r in resultats] == pytest.approx([1.0, 0.75, 0.25])


@pytest.mark.parametrize("n", [0, -1, True, np.bool_(True), 2.5, "2", None])
def test_n_invalide_avant_chargement(n):
    for fonction in (reco.recommander, reco.produits_similaires):
        with pytest.raises(ValueError, match="entier strictement positif"):
            fonction("17841", n=n)


@pytest.mark.parametrize("code", [17841, 17841.0, None, "   "])
def test_identifiant_non_textuel_ou_vide(code):
    for fonction in (reco.recommander, reco.produits_similaires):
        with pytest.raises(ValueError, match="chaîne de caractères"):
            fonction(code)


def test_serialisation_json_stricte(bundle):
    resultats = [reco.recommander("17841"), reco.produits_similaires("00A")]
    for liste in resultats:
        for ligne in liste:
            assert all(type(valeur) in (str, int, float, type(None)) for valeur in ligne.values())
    assert json.loads(json.dumps(resultats, allow_nan=False)) == resultats


def test_erreur_bundle_absent_ou_incompatible(bundle, monkeypatch, tmp_path):
    modele, _ = bundle
    absent = tmp_path / "absent.joblib"
    monkeypatch.setattr(reco, "CHEMIN_ARTEFACTS", absent)
    with pytest.raises(reco.ArtefactsRecoError, match="reco.py generer"):
        reco.recommander("17841")
    modele["metadonnees"]["version"] = -1
    reco.joblib.dump(modele, absent)
    with pytest.raises(reco.ArtefactsRecoError, match="incompatibles"):
        reco.produits_similaires("00A")


def test_echec_de_publication_preserve_le_bundle(bundle, monkeypatch):
    modele, chemin = bundle
    precedent = chemin.read_bytes()

    def echec(_bundle, fichier, **_options):
        fichier.write(b"ecriture interrompue")
        raise OSError("écriture interrompue")

    monkeypatch.setattr(reco.joblib, "dump", echec)
    with pytest.raises(OSError, match="interrompue"):
        reco._publier_artefacts(modele, chemin)
    assert chemin.read_bytes() == precedent
    assert list(chemin.parent.iterdir()) == [chemin]


def test_chargement_unique_concurrent(bundle, monkeypatch):
    chargeur = Mock(wraps=reco.joblib.load)
    monkeypatch.setattr(reco.joblib, "load", chargeur)
    with ThreadPoolExecutor(max_workers=4) as executant:
        sorties = list(executant.map(reco.recommander, ["17841"] * 8))
    assert chargeur.call_count == 1
    assert all(sortie == sorties[0] for sortie in sorties)


def test_rechargement_synthétique_dans_un_nouveau_processus(bundle, tmp_path):
    _, chemin = bundle
    script = """
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
sys.modules['psycopg'] = None
import reco
reco.CHEMIN_ARTEFACTS = Path(sys.argv[2])
print(json.dumps(reco._verifier_inference(), allow_nan=False))
"""
    execution = subprocess.run(
        [sys.executable, "-c", script, str(Path(reco.__file__).resolve().parent), str(chemin)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    resultat = json.loads(execution.stdout)
    assert resultat["inference"]["serialisation_json"] == "OK"
    assert resultat["metadonnees"]["volumes"]["lignes_achat"] == 13


def test_lecture_de_la_source_en_transaction_read_only(donnees, monkeypatch):
    achats, catalogue = donnees
    connexion, curseur = Mock(), Mock()
    connexion.__enter__ = Mock(return_value=connexion)
    connexion.__exit__ = Mock(return_value=False)
    curseur.__enter__ = Mock(return_value=curseur)
    curseur.__exit__ = Mock(return_value=False)
    connexion.cursor.return_value = curseur
    curseur.fetchone.side_effect = [("on",), (len(achats),)]
    curseur.fetchall.side_effect = [
        list(catalogue.itertuples(index=False, name=None)), list(achats.itertuples(index=False, name=None)),
    ]

    def verifier_requete(requete):
        assert connexion.read_only is True
        assert connexion.isolation_level == psycopg.IsolationLevel.REPEATABLE_READ
        assert requete.strip().startswith(("SELECT", "SHOW"))

    curseur.execute.side_effect = verifier_requete
    connecter = Mock(return_value=connexion)
    monkeypatch.setattr(psycopg, "connect", connecter)
    monkeypatch.setenv("SHOPMIND_DB_PASSWORD", "test-local")
    obtenus, catalogue_lu = reco._lire_postgresql()
    pd.testing.assert_frame_equal(obtenus, achats)
    pd.testing.assert_frame_equal(catalogue_lu, catalogue)
    assert connecter.call_args.kwargs["host"] == "localhost"
    assert connecter.call_args.kwargs["port"] == 5433
    assert connecter.call_args.kwargs["dbname"] == "shopmind_restaure"


@pytest.mark.skipif(not CHEMIN_REEL.is_file(), reason="Le bundle réel ShopMind n’a pas encore été généré.")
def test_inference_shopmind_dans_un_nouveau_processus():
    execution = subprocess.run(
        [sys.executable, str(Path(reco.__file__).resolve()), "verifier"],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(execution.stdout)["inference"]["serialisation_json"] == "OK"
