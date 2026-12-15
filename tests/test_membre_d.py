"""Vérifications du contrat HTTP de ShopMind AI."""

from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import api


class TestShopMind(TestCase):
    def setUp(self):
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)

    def test_routes_documentees(self):
        attendu = {
            "/kpi/ventes", "/produits/top", "/clients/{id}/historique",
            "/clients/{id}/segment", "/clients/{id}/churn", "/produits/{id}",
            "/clients/{id}/recommandations", "/produits/{id}/similaires",
        }
        self.assertTrue(attendu.issubset(self.client.get("/openapi.json").json()["paths"]))

    def test_segmentation_connue_et_inconnue(self):
        self.assertEqual(self.client.get("/clients/12346/segment").json()["segment"], "Réguliers")
        self.assertEqual(self.client.get("/clients/999999/segment").json()["segment"], "Nouveau / Inconnu")

    def test_historique_transmet_pagination_et_identifiant(self):
        with patch.object(api, "lire_postgresql", return_value=[]) as lire:
            r = self.client.get("/clients/0017850/historique?limite=2&decalage=3")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), [])
            lire.assert_called_once_with(api.HISTORIQUE_CLIENT, ("0017850", 2, 3))
        self.assertEqual(self.client.get("/clients/17850/historique?limite=0").status_code, 422)

    def test_fiche_produit_inconnu(self):
        with patch.object(api, "lire_postgresql", return_value=[]):
            r = self.client.get("/produits/INCONNU")
        self.assertEqual(r.status_code, 404)

    def test_top_est_une_route_statique(self):
        with patch.object(api, "lire_postgresql", return_value=[{"code_produit": "P1"}]) as lire:
            r = self.client.get("/produits/top")
        self.assertEqual(r.json(), [{"code_produit": "P1"}])
        lire.assert_called_once_with(api.TOP_PRODUITS)

    def test_churn_utilise_le_referentiel_des_profils(self):
        resultat = {"customer_id": 103, "probabilite_churn": 0.8}
        with patch.object(api, "predire_churn", return_value=resultat) as predire:
            r = self.client.get("/clients/103/churn")
        self.assertEqual(r.json(), resultat)
        predire.assert_called_once_with(103, api.lire_postgresql)
        with patch.object(api, "predire_churn", return_value=None):
            self.assertEqual(self.client.get("/clients/17850/churn").status_code, 404)

    def test_recommandations_transmettent_identifiant_texte(self):
        resultat = [{"code_produit": "P1", "methode": "Popularité — aucun historique"}]
        with patch.object(api, "recommander", return_value=resultat) as recommander:
            r = self.client.get("/clients/001/recommandations?n=1")
        self.assertEqual(r.json(), resultat)
        recommander.assert_called_once_with("001", n=1)

    def test_modele_absent_et_parametre_invalide(self):
        with patch.object(api, "produits_similaires", side_effect=api.ArtefactsRecoError):
            self.assertEqual(self.client.get("/produits/P1/similaires").status_code, 503)
            self.assertEqual(self.client.get("/produits/P1/similaires?n=0").status_code, 422)
