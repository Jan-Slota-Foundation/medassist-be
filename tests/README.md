# Tests for Vector DB Retrieval and RAG (Simple)

This folder contains pytest tests that validate retrieval from your IRIS Vector DB. The tests are designed to be run in the same environment used by `test_query.py`.

Requirements
- Python 3.9+
- `iris` python driver used by your environment (same one as in `test_query.py`)
- `sentence-transformers` library
- `pytest`

Install dependencies (example):
```pwsh
pip install pytest sentence-transformers
```

Environment variables (optional):
- `IRIS_HOST` (default: localhost)
- `IRIS_PORT` (default: 32782)
- `IRIS_NAMESPACE` (default: DEMO)
- `IRIS_USER` (default: _SYSTEM)
- `IRIS_PASSWORD` (default: ISCDEMO)
- `IRIS_TABLE_NAME` (default: Hospital.ProcessVectors)
- `SENTENCE_MODEL` (default: intfloat/multilingual-e5-large)

Running tests
```pwsh
cd testParsingTs
pytest -q
```

Notes
- Tests will be skipped if they cannot import `iris` or cannot connect to IRIS. This avoids CI failures if the DB or environment isn't available.
- The RAG test is a simplified check: it verifies that either the top department equals the expected one or the retrieved text contains the expected department (normalized). It is a simple sentinel test that helps reveal retrieval issues.

If you want stricter or fuzzy matching, update `tests/test_vector_retrieval.py` to use Levenshtein or other metrics.
