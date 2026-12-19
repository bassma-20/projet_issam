-- ShopMind | Phase 3
-- Exécuter dans shopmind_restaure après restauration des schémas du membre B.
BEGIN;

CREATE SCHEMA IF NOT EXISTS shopmind_c;

CREATE OR REPLACE VIEW shopmind_c.v_clients_commandes AS
WITH ids_staging AS (
    SELECT COALESCE(
               NULLIF(TRIM(r.invoice_no::text), ''),
               NULLIF(TRIM(r.invoiceno::text), '')
           ) AS numero_commande,
           REGEXP_REPLACE(TRIM(ids.id_client), '[.]0+$', '') AS id_client
    FROM staging_b.commande_raw AS r
    CROSS JOIN LATERAL (
        VALUES (r.customer_id::text), (r.customerid::text)
    ) AS ids(id_client)
)
SELECT c.invoice_no,
       MIN(s.id_client) AS id_client
FROM shopmind_b.commande AS c
JOIN ids_staging AS s ON s.numero_commande = c.invoice_no::text
WHERE s.id_client ~ '^[0-9]+$'
GROUP BY c.invoice_no
HAVING COUNT(DISTINCT s.id_client) = 1;

CREATE OR REPLACE VIEW shopmind_c.v_produits AS
SELECT p.stock_code AS code_produit,
       p.description AS nom_produit
FROM shopmind_b.produit AS p
WHERE p.stock_code NOT IN (
    '23444', 'AMAZONFEE', 'B', 'BANK CHARGES', 'C2',
    'CRUK', 'D', 'DOT', 'M', 'POST', 'S',
    'GIFT_0001_10', 'GIFT_0001_20', 'GIFT_0001_30',
    'GIFT_0001_40', 'GIFT_0001_50'
);

CREATE OR REPLACE VIEW shopmind_c.v_interactions AS
SELECT lc.ligne_id,
       cc.id_client,
       lc.invoice_no,
       p.code_produit,
       p.nom_produit,
       lc.quantity AS quantite,
       lc.unit_price AS prix_unitaire
FROM shopmind_b.ligne_commande AS lc
JOIN shopmind_c.v_clients_commandes AS cc ON cc.invoice_no = lc.invoice_no
JOIN shopmind_c.v_produits AS p ON p.code_produit = lc.stock_code
WHERE lc.quantity > 0;

COMMIT;

-- Contrôle des données finales et de l'unicité de ligne_id.
SELECT COUNT(*) AS interactions,
       COUNT(DISTINCT ligne_id) AS lignes_distinctes,
       COUNT(DISTINCT id_client) AS clients_actifs,
       COUNT(DISTINCT code_produit) AS produits_achetes,
       COUNT(DISTINCT (id_client, code_produit)) AS couples_client_produit,
       COUNT(*) FILTER (
           WHERE id_client IS NULL OR id_client !~ '^[0-9]+$'
              OR code_produit IS NULL
              OR quantite IS NULL OR quantite <= 0
       ) AS interactions_invalides
FROM shopmind_c.v_interactions;
