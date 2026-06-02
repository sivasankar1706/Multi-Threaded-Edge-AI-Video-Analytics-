import sqlite3

conn = sqlite3.connect("analytics.db")
cursor = conn.cursor()

# Query the latest 10 rows written by the AI pipeline
cursor.execute("SELECT * FROM detection_logs ORDER BY id DESC LIMIT 10")
rows = cursor.fetchall()

print("\n--- RECENT PIPELINE DETECTION LOGS RECOVERED FROM SQL DATABASE ---")
print(f"{'ID':<5} | {'Timestamp':<20} | {'Class Label':<15} | {'AI Confidence':<10}")
print("-" * 60)
for row in rows:
    print(f"{row[0]:<5} | {row[1]:<20} | {row[2]:<15} | {row[3]:.2f}")

conn.close()