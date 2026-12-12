from getpass import getpass
from pathlib import Path

import psycopg
from psycopg.rows import dict_row


fichier_sql = Path(__file__).with_name("historique_achats.sql")
requete = fichier_sql.read_text(encoding="utf-8")

with psycopg.connect(
    host="localhost",
    port=5433,
    dbname="shopmind_restaure",
    user="postgres",
    password=getpass("Mot de passe PostgreSQL 17 : "),
    row_factory=dict_row,
) as connexion:
    historique = connexion.execute(requete).fetchall()

print(f"Couples client-produit chargés : {len(historique):,}")
print(f"Clients distincts : {len({ligne['id_client'] for ligne in historique}):,}")

for ligne in historique[:3]:
    print(ligne)
    
    
from collections import Counter, defaultdict

achats_par_client = defaultdict(set)
noms_produits = {}

for ligne in historique:
    code = ligne["code_produit"]
    achats_par_client[ligne["id_client"]].add(code)
    noms_produits[code] = ligne["nom_produit"]

client_cible = input("ID client : ").strip()

# Accepter 17841 si l'identifiant est stocké sous la forme 17841.0
if client_cible not in achats_par_client and client_cible.isdecimal():
    client_cible = f"{client_cible}.0"

produits_deja_achetes = achats_par_client.get(client_cible)
if not produits_deja_achetes:
    print("Aucun historique d'achat trouvé pour cet ID client.")
    raise SystemExit(0)
scores = Counter()

for client, produits in achats_par_client.items():
    if client != client_cible and produits & produits_deja_achetes:
        scores.update(produits - produits_deja_achetes)

top_5 = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:5]

print(f"\nTop 5 pour le client {client_cible}")
for code, score in top_5:
    assert code not in produits_deja_achetes
    print(f"{code} | {noms_produits[code]} | {score} clients")