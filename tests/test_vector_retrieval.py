import os
import pytest
from pathlib import Path

from vector_search import (
    connect_to_iris,
    load_model,
    search_top_k,
    read_test_csv,
    normalize_text,
    IRIS_HOST,
    IRIS_PORT,
    IRIS_NAMESPACE,
    IRIS_USER,
    IRIS_PASSWORD,
)

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "testinput.csv"


@pytest.fixture(scope="session")
def iris_conn_model():
    # Skip early when dependencies are not installed.
    try:
        conn = connect_to_iris(host=IRIS_HOST, port=IRIS_PORT, namespace=IRIS_NAMESPACE, user=IRIS_USER, password=IRIS_PASSWORD)
    except Exception as e:
        pytest.skip(f"IRIS connection not available: {e}")
    try:
        model = load_model()
    except Exception as e:
        pytest.skip(f"SentenceTransformer model not available: {e}")
    yield conn, model
    try:
        conn.close()
    except Exception:
        pass


def load_cases():
    assert CSV_PATH.exists(), f"CSV file not found at {CSV_PATH}"
    rows = read_test_csv(str(CSV_PATH))
    return rows


@pytest.mark.parametrize("case", load_cases())
def test_top_department_matches_expected(iris_conn_model, case):
    conn, model = iris_conn_model
    question = case["question"]
    expected = case["department"]
    results = search_top_k(conn, model, question, top_k=1)
    assert results, f"No results returned for question: {question}"
    top_dept = results[0]["Department"]
    assert normalize_text(top_dept) == normalize_text(expected), (
        f"Top department mismatch:\nquestion: {question}\nexpected: {expected}\nactual: {top_dept}"
    )


def test_rag_simple_answer_contains_expected_department(iris_conn_model):
    # Take a few samples from the CSV and ensure the simple 'RAG' answer includes expected department
    conn, model = iris_conn_model
    cases = load_cases()[:5]
    for case in cases:
        q = case["question"]
        expected = case["department"]
        results = search_top_k(conn, model, q, top_k=3)
        # Build a simple RAG answer using the top 3 descriptions
        snippets = [r.get("Description", "") for r in results]
        rag_answer = "\n".join(snippets)
        # Ensure that our expected department is contained in the rag answer or the top department metadata
        top_dept = results[0]["Department"] if results else ""
        assert (
            normalize_text(expected) in normalize_text(rag_answer)
            or normalize_text(expected) == normalize_text(top_dept)
        ), f"RAG answer does not contain expected department for question: {q} (expected {expected})"
