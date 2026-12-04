
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "tataplay.db"

conn = sqlite3.connect(DB_PATH)

# Q2 verification
print("\n========== Q2 VERIFICATION ==========")

q2 = """
SELECT
    COUNT(*) AS total_without_success,
    SUM(CASE WHEN tenure_months = 0 THEN 1 ELSE 0 END) AS zero_tenure
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND LOWER(r.status) = 'success'
WHERE r.recharge_id IS NULL;
"""

print(conn.execute(q2).fetchone())

# Q3 city-wise RANK = 1 counts
print("\n========== Q3 CITY RANK COUNTS ==========")

q3_counts = """
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_recharge
    FROM subscribers s
    JOIN recharges r ON s.subscriber_id = r.subscriber_id
    WHERE LOWER(r.status) = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked AS (
    SELECT *,
        RANK() OVER (
            PARTITION BY city
            ORDER BY total_recharge DESC
        ) AS rank_value
    FROM subscriber_totals
)
SELECT city, COUNT(*) AS rank_one_count
FROM ranked
WHERE rank_value = 1
GROUP BY city
ORDER BY city;
"""

for row in conn.execute(q3_counts):
    print(row)

# Kolkata first four records
print("\n========== Q3 KOLKATA TOP FOUR ==========")

q3_kolkata = """
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_recharge
    FROM subscribers s
    JOIN recharges r ON s.subscriber_id = r.subscriber_id
    WHERE LOWER(r.status) = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked AS (
    SELECT *,
        RANK() OVER (
            PARTITION BY city
            ORDER BY total_recharge DESC
        ) AS rank_value,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total_recharge DESC
        ) AS dense_rank_value,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total_recharge DESC, subscriber_id
        ) AS row_number_value
    FROM subscriber_totals
)
SELECT
    subscriber_id,
    city,
    total_recharge,
    rank_value,
    dense_rank_value,
    row_number_value
FROM ranked
WHERE city = 'Kolkata'
ORDER BY row_number_value
LIMIT 4;
"""

for row in conn.execute(q3_kolkata):
    print(row)

conn.close()
