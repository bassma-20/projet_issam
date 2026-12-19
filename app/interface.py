"""Interface Streamlit de ShopMind AI."""

import os
from urllib.parse import quote

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = os.getenv("SHOPMIND_API_URL", "http://127.0.0.1:8000").rstrip("/")


def lire_api(route, **parametres):
    try:
        reponse = requests.get(API_URL + route, params=parametres, timeout=30)
    except requests.RequestException:
        st.error("Impossible de joindre l’API ShopMind. Vérifie que le serveur FastAPI est lancé.")
        return None

    try:
        donnees = reponse.json()
    except ValueError:
        st.error(f"L’API a renvoyé une réponse illisible (HTTP {reponse.status_code}).")
        return None

    if not reponse.ok:
        message = donnees.get("detail") if isinstance(donnees, dict) else None
        st.error(message if isinstance(message, str) else f"Erreur API (HTTP {reponse.status_code}).")
        return None
    return donnees


def formater_montant(valeur):
    return f"{valeur:,.2f}".replace(",", " ").replace(".", ",")


def afficher_table(lignes, colonnes):
    st.dataframe(pd.DataFrame(lignes)[list(colonnes)].rename(columns=colonnes), hide_index=True)


def tableau_de_bord():
    st.title("Tableau de bord")
    ventes = lire_api("/kpi/ventes")
    if ventes:
        donnees = pd.DataFrame(ventes)
        pays = st.selectbox("Pays de livraison", ["Tous les pays"] + sorted(donnees["pays"].unique()))
        if pays != "Tous les pays":
            donnees = donnees[donnees["pays"] == pays]

        ca, commandes = st.columns(2)
        ca.metric("Chiffre d’affaires", formater_montant(donnees["chiffre_affaires"].sum()))
        commandes.metric("Commandes", f"{donnees['nb_commandes'].sum():,}".replace(",", " "))
        mensuel = donnees.groupby("mois", as_index=False)["chiffre_affaires"].sum()
        fig = px.line(mensuel, x="mois", y="chiffre_affaires", markers=True,
                      title="Évolution mensuelle",
                      labels={"mois": "Mois", "chiffre_affaires": "Chiffre d’affaires"})
        st.plotly_chart(fig)
    elif ventes == []:
        st.info("Aucune vente enregistrée.")

    top = lire_api("/produits/top")
    if top:
        classement = pd.DataFrame(top).sort_values("chiffre_affaires")
        fig = px.bar(classement, x="chiffre_affaires", y="nom_produit", orientation="h",
                     title="Top 5 des références facturées, tous pays",
                     labels={"nom_produit": "Référence", "chiffre_affaires": "Chiffre d’affaires"})
        st.plotly_chart(fig)


def clients():
    st.title("Clients")
    transaction, profil = st.tabs(["Historique et segmentation", "Risque de churn"])

    with transaction:
        with st.form("transactions"):
            identifiant = st.text_input("Identifiant transactionnel (CustomerID)", value="17850")
            page = st.number_input("Page de l’historique", min_value=1, step=1)
            chercher = st.form_submit_button("Afficher le client")

        if chercher and identifiant.strip():
            id_client = quote(identifiant.strip(), safe="")
            segment = lire_api(f"/clients/{id_client}/segment")
            if segment:
                st.metric("Segment RFM", segment["segment"])
            historique = lire_api(f"/clients/{id_client}/historique", limite=20, decalage=(page - 1) * 20)
            if historique:
                afficher_table(historique, {
                    "numero_commande": "Commande", "date_commande": "Date", "nom_produit": "Produit",
                    "quantite": "Quantité", "prix_unitaire": "Prix unitaire", "montant": "Montant",
                })
            elif historique == []:
                st.info("Aucune ligne d’achat sur cette page.")
        elif chercher:
            st.warning("Saisis un identifiant client.")

    with profil:
        st.caption("Le modèle de churn utilise les identifiants du fichier de profils clients.")
        with st.form("profil_churn"):
            identifiant = st.text_input("Identifiant du profil", value="103")
            chercher = st.form_submit_button("Évaluer le risque")

        if chercher and identifiant.strip():
            donnees = lire_api(f"/clients/{quote(identifiant.strip(), safe='')}/churn")
            if donnees:
                risque, probabilite, delai = st.columns(3)
                risque.metric("Niveau de risque", donnees["niveau_risque"])
                probabilite.metric("Probabilité estimée", f"{donnees['probabilite_churn']:.1%}")
                jours = donnees["jours_dernier_achat"]
                delai.metric("Jours depuis le dernier achat", str(jours) if jours is not None else "—")
        elif chercher:
            st.warning("Saisis un identifiant de profil.")


def produits():
    st.title("Produits")
    with st.form("produits"):
        code = st.text_input("Code produit (StockCode)", value="85123A")
        chercher = st.form_submit_button("Afficher le produit")

    if chercher and code.strip():
        route = f"/produits/{quote(code.strip(), safe='')}"
        fiche = lire_api(route)
        if fiche:
            st.subheader(fiche["nom_produit"])
            unites, chiffre, prix = st.columns(3)
            unites.metric("Unités vendues", fiche["quantite_vendue"])
            chiffre.metric("Chiffre d’affaires", formater_montant(fiche["chiffre_affaires"]))
            prix_catalogue = fiche["prix_catalogue"]
            prix.metric("Prix catalogue", formater_montant(prix_catalogue) if prix_catalogue is not None else "—")

            st.subheader("Produits similaires")
            voisins = lire_api(route + "/similaires", n=5)
            if voisins:
                afficher_table(voisins, {"code_produit": "Code", "nom_produit": "Produit", "score_similarite": "Similarité"})
            elif voisins == []:
                st.info("Aucun produit similaire trouvé.")
    elif chercher:
        st.warning("Saisis un code produit.")


def recommandations():
    st.title("Recommandations")
    with st.form("recommandations"):
        identifiant = st.text_input("Identifiant transactionnel (CustomerID)", value="17850")
        chercher = st.form_submit_button("Obtenir les recommandations")

    if chercher and identifiant.strip():
        route = f"/clients/{quote(identifiant.strip(), safe='')}/recommandations"
        suggestions = lire_api(route, n=5)
        if suggestions:
            afficher_table(suggestions, {
                "rang_final": "Rang", "code_produit": "Code", "nom_produit": "Produit", "methode": "Méthode",
            })
        elif suggestions == []:
            st.info("Aucun produit à recommander pour cet identifiant.")
    elif chercher:
        st.warning("Saisis un identifiant client.")


def afficher_application():
    st.set_page_config(page_title="ShopMind AI", layout="wide")
    st.sidebar.title("ShopMind AI")
    pages = {
        "Tableau de bord": tableau_de_bord,
        "Clients": clients,
        "Produits": produits,
        "Recommandations": recommandations,
    }
    page = st.sidebar.radio("Navigation", list(pages))
    pages[page]()


if __name__ == "__main__":
    afficher_application()
