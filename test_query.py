import iris
from sentence_transformers import SentenceTransformer


IRIS_HOST = "localhost"
IRIS_PORT = 32782
IRIS_NAMESPACE = "DEMO"
IRIS_USER = "_SYSTEM"
IRIS_PASSWORD = "ISCDEMO"

# Model for Czech language support
# 'intfloat/multilingual-e5-large' is excellent for multilingual retrieval
MODEL_NAME = 'intfloat/multilingual-e5-large' 
# ---------------------------------------------------------
# 1. CONNECT TO IRIS
# ---------------------------------------------------------
print(f"Connecting to IRIS at {IRIS_HOST}:{IRIS_PORT}...")
conn = iris.connect(IRIS_HOST, IRIS_PORT, IRIS_NAMESPACE, IRIS_USER, IRIS_PASSWORD)
cursor = conn.cursor()
print("Connected.")

TABLE_NAME = "Hospital.ProcessVectors"
model = SentenceTransformer(MODEL_NAME)

# ---------------------------------------------------------
# 6. TEST SEARCH
# ---------------------------------------------------------
print("\nTesting Search: 'Who handles IT security?' (Kdo řeší bezpečnost IT?)")
test_query = "query: Fasování kancelářských potřeb." # e5 query prefix
query_vector = model.encode(test_query, normalize_embeddings=True).tolist()
query_vector_str = str(query_vector)

search_sql = f"""
SELECT TOP 3 Department, ProcessName, Description 
FROM {TABLE_NAME}
ORDER BY VECTOR_DOT_PRODUCT(ProcessVector, TO_VECTOR(?, DOUBLE)) DESC
"""

cursor.execute(search_sql, [query_vector_str])
results = cursor.fetchall()

for row in results:
    with open("test_results.txt", "a", encoding="utf-8") as f:
        f.write(f"\nDept: {row[0]}\nProcess: {row[1]}\nDesc: {row[2]}\n{'-'*20}\n")

conn.close()