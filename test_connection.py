from ingestion.connection import get_connection

conn = get_connection()

try:
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            CURRENT_USER(),
            CURRENT_ROLE(),
            CURRENT_DATABASE(),
            CURRENT_SCHEMA(),
            CURRENT_WAREHOUSE()
    """)

    print(cursor.fetchone())
    cursor.close()

finally:
    conn.close()