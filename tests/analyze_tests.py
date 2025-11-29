import csv
import sys
from pathlib import Path

# Add parent directory to path so we can import vector_search
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Set stdout to use UTF-8 encoding for proper Czech character display on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

from vector_search import (
    connect_to_iris,
    load_model,
    search_top_k,
    normalize_text,
    IRIS_HOST,
    IRIS_PORT,
    IRIS_NAMESPACE,
    IRIS_USER,
    IRIS_PASSWORD,
)

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "testinput.csv"


def load_cases():
    with CSV_PATH.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    # Map your headers -> expected keys
    # You already use "oddeleni" and "otazka"
    for r in rows:
        r["department"] = r["oddeleni"]
        r["question"] = r["otazka"]
    return rows


def main(top_k: int = 5, max_print: int = 30):
    conn = connect_to_iris(
        host=IRIS_HOST,
        port=IRIS_PORT,
        namespace=IRIS_NAMESPACE,
        user=IRIS_USER,
        password=IRIS_PASSWORD,
    )
    model = load_model()

    rows = load_cases()
    wrong_cases = []

    for case in rows:
        q = case["question"]
        expected = normalize_text(case["department"])

        results = search_top_k(conn, model, q, top_k=top_k)

        if not results:
            wrong_cases.append(
                {
                    "question": q,
                    "expected": case["department"],
                    "reason": "no_results",
                    "results": [],
                }
            )
            continue

        top_dept = normalize_text(results[0]["Department"] or "")

        # If top result is correct, skip (it's OK)
        if top_dept == expected:
            continue

        # Find rank of expected department in top_k (if present)
        rank = None
        for idx, r in enumerate(results):
            if normalize_text(r["Department"] or "") == expected:
                rank = idx + 1  # 1-based
                break

        wrong_cases.append(
            {
                "question": q,
                "expected": case["department"],
                "rank_of_expected": rank,
                "results": results,
            }
        )

    conn.close()

    print(f"Total test cases: {len(rows)}")
    print(f"Wrong / non-top-1 cases: {len(wrong_cases)}\n")

    # Print only first N cases to keep it readable
    for idx, case in enumerate(wrong_cases[:max_print], 1):
        print("=" * 80)
        print(f"Case #{idx}")
        print(f"Question: {case['question']}")
        print(f"Expected department: {case['expected']}")
        print(f"Expected dept rank in top_{top_k}: {case['rank_of_expected']}")
        print("Top results:")

        for i, r in enumerate(case["results"], 1):
            desc = (r.get("Description") or "").replace("\n", " ")
            if len(desc) > 250:
                desc = desc[:250] + "..."
            score = r.get('score')
            # Handle both float and string score values
            if isinstance(score, str):
                try:
                    score = float(score)
                    score_str = f"{score:.4f}"
                except (ValueError, TypeError):
                    score_str = str(score)
            else:
                score_str = f"{score:.4f}"
            print(
                f"  {i}. Dept={r.get('Department')} | "
                f"Process={r.get('ProcessName')} | "
                f"score={score_str}"
            )
            print(f"     Desc: {desc}")

    # Optionally: write full JSON somewhere if needed
    # import json
    # (ROOT / "wrong_cases.json").write_text(
    #     json.dumps(wrong_cases, ensure_ascii=False, indent=2),
    #     encoding="utf-8",
    # )


if __name__ == "__main__":
    main(top_k=5, max_print=30)