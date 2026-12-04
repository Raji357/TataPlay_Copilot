
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "tataplay.db"
SQL_PATH = BASE_DIR / "sql" / "queries.sql"

conn = sqlite3.connect(DB_PATH)

sql_text = SQL_PATH.read_text(encoding="utf-8")
queries = [q.strip() for q in sql_text.split(";") if q.strip()]

for i, query in enumerate(queries, start=1):
    print(f"\n========== QUERY {i} ==========")

    cursor = conn.execute(query)
    columns = [col[0] for col in cursor.description]
    rows = cursor.fetchall()

    print(columns)

    for row in rows[:10]:
        print(row)

    print("Total rows:", len(rows))

conn.close()

print("\nALL QUERIES EXECUTED SUCCESSFULLY!")
