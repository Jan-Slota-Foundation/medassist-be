import csv
import os
import unicodedata
from typing import List, Dict, Optional

try:
    import iris
except Exception:
    iris = None  # tests should skip if iris isn't available

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None


IRIS_HOST = os.getenv("IRIS_HOST", "localhost")
IRIS_PORT = int(os.getenv("IRIS_PORT", 32782))
IRIS_NAMESPACE = os.getenv("IRIS_NAMESPACE", "DEMO")
IRIS_USER = os.getenv("IRIS_USER", "_SYSTEM")
IRIS_PASSWORD = os.getenv("IRIS_PASSWORD", "ISCDEMO")
TABLE_NAME = os.getenv("IRIS_TABLE_NAME", "Hospital.ProcessVectors")
MODEL_NAME = os.getenv("SENTENCE_MODEL", "intfloat/multilingual-e5-large")


def normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return "".join(c for c in t if c.isalnum() or c.isspace()).lower().strip()


def connect_to_iris(
    host: str = IRIS_HOST,
    port: int = IRIS_PORT,
    namespace: str = IRIS_NAMESPACE,
    user: str = IRIS_USER,
    password: str = IRIS_PASSWORD,
):
    if iris is None:
        raise RuntimeError("iris module not available")
    conn = iris.connect(host, port, namespace, user, password)
    return conn


def load_model(model_name: str = MODEL_NAME):
    if SentenceTransformer is None:
        raise RuntimeError("sentence_transformers.SentenceTransformer not available")
    return SentenceTransformer(model_name)


def search_top_k(
    conn,
    model,
    query: str,
    top_k: int = 3,
    table_name: str = TABLE_NAME,
) -> List[Dict]:
    """Encode query and perform dot-product search on IRIS. Returns list of rows with fields.

    Each result is a dict: {"Department","ProcessName","Description","score"}
    """
    cursor = conn.cursor()
    query_vector = model.encode(query, normalize_embeddings=True).tolist()
    query_vector_str = str(query_vector)

    search_sql = f"""
SELECT TOP {top_k} Department, ProcessName, Description,
VECTOR_DOT_PRODUCT(ProcessVector, TO_VECTOR(?, DOUBLE)) as score
FROM {table_name}
ORDER BY score DESC
"""
    cursor.execute(search_sql, [query_vector_str])
    results = cursor.fetchall()
    out = []
    for row in results:
        out.append({
            "Department": row[0],
            "ProcessName": row[1],
            "Description": row[2],
            "score": row[3],
        })
    return out


def read_test_csv(csv_path: str):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({"department": r.get("oddeleni"), "question": r.get("otazka")})
    return rows


if __name__ == "__main__":
    print("vector_search.py CLI: call functions from other code or run tests with pytest")
