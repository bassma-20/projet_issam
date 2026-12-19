WITH clients_par_commande AS (
    SELECT c.invoice_no,
        MIN(ids.id_client) AS id_client
    FROM shopmind_b.commande AS c
        JOIN staging_b.commande_raw AS r ON c.invoice_no::text = COALESCE(
            NULLIF(TRIM(r.invoice_no::text), ''),
            NULLIF(TRIM(r.invoiceno::text), '')
        )
        CROSS JOIN LATERAL (
            VALUES (NULLIF(TRIM(r.customer_id::text), '')),
                (NULLIF(TRIM(r.customerid::text), ''))
        ) AS ids(id_client)
    WHERE ids.id_client IS NOT NULL
    GROUP BY c.invoice_no
    HAVING COUNT(DISTINCT ids.id_client) = 1
)
SELECT cc.id_client,
    lc.stock_code AS code_produit,
    p.description AS nom_produit,
    SUM(lc.quantity) AS quantite_totale,
    COUNT(DISTINCT lc.invoice_no) AS nb_commandes
FROM clients_par_commande AS cc
    JOIN shopmind_b.ligne_commande AS lc ON lc.invoice_no = cc.invoice_no
    JOIN shopmind_b.produit AS p ON p.stock_code = lc.stock_code
WHERE lc.quantity > 0
    AND lc.stock_code NOT IN (
        '23444',
        'AMAZONFEE',
        'B',
        'BANK CHARGES',
        'C2',
        'CRUK',
        'D',
        'DOT',
        'M',
        'POST',
        'S',
        'GIFT_0001_10',
        'GIFT_0001_20',
        'GIFT_0001_30',
        'GIFT_0001_40',
        'GIFT_0001_50'
    )
GROUP BY cc.id_client,
    lc.stock_code,
    p.description;