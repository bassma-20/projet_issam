import pandas as pd
from urllib.parse import quote_plus
from sqlalchemy import create_engine, text

USER = "postgres"
PASSWORD = quote_plus("bassma123")  # remplace par ton vrai mot de passe PostgreSQL si différent
HOST = "localhost"
PORT = "5432"
DB = "postgres"

DATABASE_URL = f"postgresql://{USER}:{PASSWORD}@{HOST}:{PORT}/{DB}"

# client_encoding=latin1 évite les erreurs d'encodage Windows/psycopg2
engine = create_engine(
    DATABASE_URL,
    connect_args={"options": "-c client_encoding=LATIN1"}
)

# 1. Charger client.csv tout en texte (dtype=str)
df_cli = pd.read_csv("brut/client.csv", dtype=str, encoding="latin1")
df_cli.columns = [
    "customer_id", "gender", "age", "city", "membership_type",
    "total_spend", "items_purchased", "average_rating",
    "discount_applied", "days_since_last_purchase", "satisfaction_level"
]

# 2. Charger commande.csv tout en texte (dtype=str)
df_cmd = pd.read_csv("brut/commande.csv", dtype=str, encoding="latin1")
df_cmd.columns = [
    "invoice_no", "stock_code", "description", "quantity",
    "invoice_date", "unit_price", "customer_id", "country"
]

with engine.begin() as conn:
    conn.execute(text("TRUNCATE TABLE staging_b.client_raw RESTART IDENTITY;"))
    conn.execute(text("TRUNCATE TABLE staging_b.commande_raw RESTART IDENTITY;"))

df_cli.to_sql("client_raw", engine, schema="staging_b", if_exists="append", index=False, chunksize=5000)
df_cmd.to_sql("commande_raw", engine, schema="staging_b", if_exists="append", index=False, chunksize=5000)

print(f"Import terminé : client_raw={len(df_cli)} lignes, commande_raw={len(df_cmd)} lignes.")