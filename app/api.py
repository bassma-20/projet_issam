"""API ShopMind AI pour les ventes, les clients et les produits."""

import json
import os
from functools import lru_cache
from pathlib import Path

import psycopg
from fastapi import FastAPI, HTTPException, Query
from psycopg.rows import dict_row

from reco import ArtefactsRecoError, produits_similaires, recommander

from .churn import predire_churn

app = FastAPI(title="ShopMind AI")

VENTES_PAR_MOIS_ET_PAYS = """
    SELECT TO_CHAR(c.invoice_date, 'YYYY-MM') AS mois,
           c.country AS pays,
           SUM(l.quantity * l.unit_price) AS chiffre_affaires,
           COUNT(DISTINCT c.invoice_no) AS nb_commandes
    FROM shopmind_b.commande AS c
    JOIN shopmind_b.ligne_commande AS l ON l.invoice_no = c.invoice_no
    GROUP BY mois, pays
    ORDER BY mois, pays
"""

TOP_PRODUITS = """
    SELECT p.stock_code AS code_produit,
           p.description AS nom_produit,
           SUM(l.quantity) AS quantite_vendue,
           SUM(l.quantity * l.unit_price) AS chiffre_affaires
    FROM shopmind_b.ligne_commande AS l
    JOIN shopmind_b.produit AS p ON p.stock_code = l.stock_code
    GROUP BY p.stock_code, p.description
    ORDER BY chiffre_affaires DESC, p.stock_code
    LIMIT 5
"""

HISTORIQUE_CLIENT = """
    SELECT c.invoice_no AS numero_commande,
           c.invoice_date AS date_commande,
           c.country AS pays,
           p.stock_code AS code_produit,
           p.description AS nom_produit,
           l.quantity AS quantite,
           l.unit_price AS prix_unitaire,
           l.quantity * l.unit_price AS montant
    FROM shopmind_c.v_clients_commandes AS cc
    JOIN shopmind_b.commande AS c ON c.invoice_no = cc.invoice_no
    JOIN shopmind_b.ligne_commande AS l ON l.invoice_no = c.invoice_no
    JOIN shopmind_b.produit AS p ON p.stock_code = l.stock_code
    WHERE cc.id_client = %s
    ORDER BY c.invoice_date DESC, c.invoice_no DESC, l.ligne_id
    LIMIT %s OFFSET %s
"""

FICHE_PRODUIT = """
    SELECT p.stock_code AS code_produit,
           p.description AS nom_produit,
           p.default_unit_price AS prix_catalogue,
           COALESCE(SUM(l.quantity), 0) AS quantite_vendue,
           COALESCE(SUM(l.quantity * l.unit_price), 0) AS chiffre_affaires
    FROM shopmind_b.produit AS p
    LEFT JOIN shopmind_b.ligne_commande AS l ON l.stock_code = p.stock_code
    WHERE p.stock_code = %s
    GROUP BY p.stock_code, p.description, p.default_unit_price
"""


def lire_postgresql(requete: str, parametres: tuple = ()):
    try:
        with psycopg.connect(
            host=os.getenv("PGHOST", "localhost"),
            port=os.getenv("PGPORT", "5432"),
            dbname=os.getenv("PGDATABASE", "shopmind_restaure"),
            user=os.getenv("PGUSER", "postgres"),
            password=os.getenv("SHOPMIND_DB_PASSWORD") or os.getenv("PGPASSWORD"),
            connect_timeout=5,
            row_factory=dict_row,
        ) as connexion:
            connexion.read_only = True
            return connexion.execute(requete, parametres).fetchall()
    except psycopg.OperationalError as exc:
        raise HTTPException(status_code=503, detail="PostgreSQL indisponible.") from exc


@lru_cache(maxsize=1)
def charger_segments():
    return json.loads(Path(__file__).with_name("segments_rfm.json").read_text(encoding="utf-8"))


@app.get("/kpi/ventes", summary="Consulter les ventes par mois et par pays")
def ventes():
    return lire_postgresql(VENTES_PAR_MOIS_ET_PAYS)


@app.get("/produits/top", summary="Classer les cinq premiers produits par chiffre d’affaires")
def top_produits():
    return lire_postgresql(TOP_PRODUITS)


@app.get("/clients/{id}/historique", summary="Consulter les lignes d’achat d’un client")
def historique_client(
    id: str,
    limite: int = Query(default=20, ge=1, le=100),
    decalage: int = Query(default=0, ge=0),
):
    id_client = id.strip()
    if not id_client:
        raise HTTPException(status_code=422, detail="Identifiant client vide.")
    return lire_postgresql(HISTORIQUE_CLIENT, (id_client, limite, decalage))


@app.get("/clients/{id}/segment", summary="Consulter le segment RFM d'un client transactionnel")
def segment_client(id: str):
    id_client = id.strip()
    if not id_client:
        raise HTTPException(status_code=422, detail="Identifiant client vide.")
    try:
        segment = charger_segments().get(id_client, "Nouveau / Inconnu")
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Segmentation RFM indisponible.") from exc
    return {"id_client": id_client, "segment": segment}


@app.get("/clients/{id}/churn", summary="Estimer le risque de départ d'un profil client")
def churn_client(id: int):
    if id < 1:
        raise HTTPException(status_code=422, detail="L’identifiant de profil doit être positif.")
    try:
        resultat = predire_churn(id, lire_postgresql)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if resultat is None:
        raise HTTPException(status_code=404, detail="Profil client introuvable dans le référentiel churn.")
    return resultat


@app.get("/produits/{id}", summary="Consulter la fiche d’un produit")
def fiche_produit(id: str):
    code_produit = id.strip()
    if not code_produit:
        raise HTTPException(status_code=422, detail="Code produit vide.")
    produits = lire_postgresql(FICHE_PRODUIT, (code_produit,))
    if not produits:
        raise HTTPException(status_code=404, detail="Produit introuvable.")
    return produits[0]


@app.get("/clients/{id}/recommandations", summary="Recommander des produits à un client")
def recommandations_client(id: str, n: int = Query(default=5, ge=1)):
    try:
        return recommander(id, n=n)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ArtefactsRecoError as exc:
        raise HTTPException(status_code=503, detail="Recommandations indisponibles.") from exc


@app.get("/produits/{id}/similaires", summary="Trouver des produits similaires")
def similaires_produit(id: str, n: int = Query(default=5, ge=1)):
    try:
        return produits_similaires(id, n=n)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ArtefactsRecoError as exc:
        raise HTTPException(status_code=503, detail="Recommandations indisponibles.") from exc
