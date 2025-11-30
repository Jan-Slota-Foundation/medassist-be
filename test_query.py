import iris
from sentence_transformers import SentenceTransformer
from typing import Any, Dict, List, Optional
import requests
import json
import copy

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
IRIS_HOST = "localhost"
IRIS_PORT = 32782
IRIS_NAMESPACE = "DEMO"
IRIS_USER = "_SYSTEM"
IRIS_PASSWORD = "ISCDEMO"

MODEL_NAME = "intfloat/multilingual-e5-large"
TABLE_NAME = "Hospital.ProcessVectors"
MAIN_DEPT_TABLE = "Hospital.MainDeptVectors"

AGENT_URL = (
    "https://hadedvade.app.n8n.cloud/webhook/c09e05fe-34af-45f7-a76b-2b867729acbf"
)

SUB_AGENT_URL = (
    "https://hadedvade.app.n8n.cloud/webhook/c09e05fe-34af-45f7-a76b-2b867729acbf"
)


# ---------------------------------------------------------
# CONNECT TO IRIS + MODEL
# ---------------------------------------------------------
def connect_to_iris() -> iris.IRISConnection:
    print(f"Connecting to IRIS at {IRIS_HOST}:{IRIS_PORT}...")
    conn = iris.connect(
        IRIS_HOST, IRIS_PORT, IRIS_NAMESPACE, IRIS_USER, IRIS_PASSWORD
    )
    print("Connected.")
    return conn


def load_model() -> SentenceTransformer:
    print(f"Loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    return model


def _shorten_text(s: Optional[str], max_chars: int = 200) -> Optional[str]:
    """Return a truncated version of text for terminal display.

    Keeps the original text unchanged; only used for debug/prints.
    """
    if s is None:
        return s
    s = str(s)
    if len(s) <= max_chars:
        return s
    # trim trailing whitespace and return with ellipsis
    return s[:max_chars].rstrip() + "..."


def _truncate_payload_for_debug(payload: Dict[str, Any], max_chars: int = 200) -> Dict[str, Any]:
    """Return a shallow-deep copy of payload with 'description' fields shortened for debug printing.

    This avoids printing full multiline descriptions to the terminal while keeping the
    original payload unmodified for sending to the agent.
    """
    p = copy.deepcopy(payload)
    hits = p.get("hits")
    if isinstance(hits, list):
        for h in hits:
            if isinstance(h, dict) and "description" in h:
                h["description"] = _shorten_text(h.get("description"), max_chars)
    return p


def _truncate_descs_in_obj(obj: Any, max_chars: int = 200) -> Any:
    """Recursively truncate any 'description' string found in dicts inside obj.

    Used for truncating agent responses for debug printing.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k.lower() == "description" and isinstance(v, str):
                out[k] = _shorten_text(v, max_chars)
            else:
                out[k] = _truncate_descs_in_obj(v, max_chars)
        return out
    if isinstance(obj, list):
        return [_truncate_descs_in_obj(o, max_chars) for o in obj]
    return obj


# ---------------------------------------------------------
# SEARCH - STEP 1: MAIN DEPARTMENT
# ---------------------------------------------------------
def search_main_department(
    conn: iris.IRISConnection,
    model: SentenceTransformer,
    question: str,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """
    Vector search over Hospital.MainDeptVectors.
    Returns list {"MainDepartment": str, "Description": str, "score": float}.
    """
    cursor = conn.cursor()
    query = f"query: {question}"
    q_vec = model.encode(query, normalize_embeddings=True).tolist()
    q_vec_str = str(q_vec)

    sql = f"""
    SELECT TOP {top_k}
        MainDepartment,
        Description,
        VECTOR_DOT_PRODUCT(DeptVector, TO_VECTOR(?, DOUBLE)) AS score
    FROM {MAIN_DEPT_TABLE}
    ORDER BY score DESC
    """

    cursor.execute(sql, [q_vec_str])
    rows = cursor.fetchall()

    return [
        {
            "MainDepartment": row[0],
            "Description": row[1],
            "score": float(row[2]),
        }
        for row in rows
    ]


# ---------------------------------------------------------
# SEARCH - STEP 2: PROCESSES WITHIN MAIN DEPARTMENT
# ---------------------------------------------------------
def search_within_main_department(
    conn: iris.IRISConnection,
    model: SentenceTransformer,
    question: str,
    main_dept: str,
    top_k: int = 30,
) -> List[Dict[str, Any]]:
    """
    Vector search over Hospital.ProcessVectors,
    restricted to a specific MainDepartment.
    """
    cursor = conn.cursor()
    query = f"query: {question}"
    q_vec = model.encode(query, normalize_embeddings=True).tolist()
    q_vec_str = str(q_vec)

    sql = f"""
    SELECT TOP {top_k}
        MainDepartment,
        Department,
        ProcessName,
        Description,
        SourceFile,
        VECTOR_DOT_PRODUCT(ProcessVector, TO_VECTOR(?, DOUBLE)) AS score
    FROM {TABLE_NAME}
    WHERE MainDepartment = ?
    ORDER BY score DESC
    """

    cursor.execute(sql, [q_vec_str, main_dept])
    rows = cursor.fetchall()

    return [
        {
            "MainDepartment": row[0],
            "Department": row[1],
            "ProcessName": row[2],
            "Description": row[3],
            "SourceFile": row[4],
            "score": float(row[5]),
        }
        for row in rows
    ]


# ---------------------------------------------------------
# SEARCH - STEP 3: FLAT SEARCH (VECTOR + IFIND)
# ---------------------------------------------------------
def search_process_vector(
    conn: iris.IRISConnection,
    model: SentenceTransformer,
    question: str,
    top_k: int = 30,
) -> List[Dict[str, Any]]:
    """
    Vector search over Hospital.ProcessVectors (flat).
    """
    cursor = conn.cursor()
    query = f"query: {question}"
    q_vec = model.encode(query, normalize_embeddings=True).tolist()
    q_vec_str = str(q_vec)

    sql = f"""
    SELECT TOP {top_k}
        MainDepartment,
        Department,
        ProcessName,
        Description,
        SourceFile,
        VECTOR_DOT_PRODUCT(ProcessVector, TO_VECTOR(?, DOUBLE)) AS score
    FROM {TABLE_NAME}
    ORDER BY score DESC
    """

    cursor.execute(sql, [q_vec_str])
    rows = cursor.fetchall()

    return [
        {
            "MainDepartment": row[0],
            "Department": row[1],
            "ProcessName": row[2],
            "Description": row[3],
            "SourceFile": row[4],
            "score": float(row[5]),
            "method": "vector"
        }
        for row in rows
    ]


def search_process_ifind(
    conn: iris.IRISConnection,
    question: str,
    top_k: int = 30,
) -> List[Dict[str, Any]]:
    """
    Text search over Hospital.ProcessVectors using iFind.
    """
    cursor = conn.cursor()
    
    # Simple keyword extraction or just pass the query.
    # For %FIND, we can use the whole string if it's simple.
    # Let's try to just pass the query first.
    # Note: %FIND might require specific syntax for multiple words.
    # We'll try to use the query as is.
    
    sql = f"""
    SELECT TOP {top_k}
        MainDepartment,
        Department,
        ProcessName,
        Description,
        SourceFile,
        0.0 AS score
    FROM {TABLE_NAME}
    WHERE Description %FIND ?
    """

    try:
        cursor.execute(sql, [question])
        rows = cursor.fetchall()
    except Exception as e:
        print(f"iFind search failed: {e}")
        return []

    return [
        {
            "MainDepartment": row[0],
            "Department": row[1],
            "ProcessName": row[2],
            "Description": row[3],
            "SourceFile": row[4],
            "score": 0.0, # iFind doesn't return a score easily in this syntax
            "method": "ifind"
        }
        for row in rows
    ]


# ---------------------------------------------------------
# BUILD PAYLOAD – MAIN DEPARTMENTS
# ---------------------------------------------------------
def build_agent_payload_main(
    query: str,
    results: List[Dict[str, Any]],
    max_hits: int = 5,
) -> Dict[str, Any]:
    """
    Payload for agent at Main Department level.

    results: [{"MainDepartment": "...", "Description": "...", "score": 0.9}, ...]
    """
    hits: List[Dict[str, Any]] = []

    for idx, r in enumerate(results[:max_hits], start=1):
        name = (r.get("MainDepartment") or "").strip() or "Unknown"
        description = (r.get("Description") or "").strip()
        confidence = float(r.get("score") or 0.0)

        hits.append(
            {
                "number": idx,
                "Name": name,
                "description": description,
                "processies": [],
                "confidence": confidence,
            }
        )

    return {
        "query": query,
        "hits": hits,
    }


# ---------------------------------------------------------
# BUILD PAYLOAD – SUB-DEPARTMENTS
# ---------------------------------------------------------
def build_agent_payload(
    query: str,
    results: List[Dict[str, Any]],
    max_hits: int = 8,
    max_processes_per_hit: int = 4,
    max_desc_chars: int = 400,
) -> Dict[str, Any]:
    """
    Converts raw vector hits to compact payload for LLM agent.

    results: list of dicts from search
    (Department, ProcessName, Description, score, ...)
    """

    grouped: Dict[str, Dict[str, Any]] = {}

    for r in results:
        dept = (r.get("Department") or "").strip() or "Unknown"

        if dept not in grouped:
            grouped[dept] = {
                "Name": dept,
                "description": "",
                "processies": [],
                "confidence": float(r.get("score") or 0.0),
            }

        g = grouped[dept]

        # confidence = max(score)
        score = float(r.get("score") or 0.0)
        if score > g["confidence"]:
            g["confidence"] = score

        # description – first reasonable, shortened description
        if not g["description"]:
            desc = (r.get("Description") or "").replace("\n", " ").strip()
            if desc:
                if len(desc) > max_desc_chars:
                    desc = desc[:max_desc_chars] + "..."
                g["description"] = desc

        # processies – unique process names, limited by count
        proc_name = (r.get("ProcessName") or "").strip()
        if proc_name and proc_name not in g["processies"]:
            if len(g["processies"]) < max_processes_per_hit:
                g["processies"].append(proc_name)

    # sort by confidence and cut off at max_hits
    hits = sorted(
        grouped.values(),
        key=lambda h: h["confidence"],
        reverse=True,
    )[:max_hits]

    # add "number" 1..N
    for idx, h in enumerate(hits, start=1):
        h["number"] = idx

    payload = {
        "query": query,
        "hits": hits,
    }
    return payload


# ---------------------------------------------------------
# RERANK – MAIN DEPARTMENTS
# ---------------------------------------------------------
def rerank_main_with_agent(
    agent_url: str,
    query: str,
    results: List[Dict[str, Any]],
    max_hits_for_agent: int = 5,
    timeout: int = 20,
    session: Optional[requests.Session] = None,
    debug: bool = False,
) -> List[Dict[str, Any]]:
    """
    Re-ranking of Main Departments.
    Returns list of hits:
    {"number", "Name", "description", "processies", "confidence"}
    """

    payload = build_agent_payload_main(
        query=query,
        results=results,
        max_hits=max_hits_for_agent,
    )

    if debug:
        print("\n[DEBUG] Main-dept candidates BEFORE LLM rerank:")
        for h in payload["hits"]:
            print(
                f"  {h['number']}. {h['Name']} "
                f"(confidence: {h['confidence']:.4f})"
            )
        print("\n[DEBUG] Payload sent to main-dept agent:")
        print(json.dumps(_truncate_payload_for_debug(payload), indent=2, ensure_ascii=False))

    http = session or requests
    resp = http.post(agent_url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    if debug:
        print("\n[DEBUG] Agent response (main-dept):")
        print(json.dumps(_truncate_descs_in_obj(data), indent=2, ensure_ascii=False))

    output = data.get("output", "")
    if isinstance(output, str):
        # Strip markdown code blocks
        output = output.strip()
        if output.startswith("```"):
            output = output.split("```")[1]
            if output.startswith("json"):
                output = output[4:]
        output = output.strip()
        try:
            data = json.loads(output)
        except json.JSONDecodeError:
            pass

    order = data.get("order", [])
    if not isinstance(order, list):
        return payload["hits"]

    hits_by_number = {int(h["number"]): h for h in payload["hits"]}
    ordered_hits: List[Dict[str, Any]] = []
    used = set()

    for n in order:
        try:
            n_int = int(n)
        except (TypeError, ValueError):
            continue
        if n_int in used:
            continue
        h = hits_by_number.get(n_int)
        if h is not None:
            ordered_hits.append(h)
            used.add(n_int)

    # add missing candidates
    for h in payload["hits"]:
        if h["number"] not in used:
            ordered_hits.append(h)

    if debug:
        print("\n[DEBUG] Main-dept candidates AFTER LLM rerank:")
        for h in ordered_hits:
            print(
                f"  {h['number']}. {h['Name']} "
                f"(confidence: {h['confidence']:.4f})"
            )

    return ordered_hits


# ---------------------------------------------------------
# RERANK – SUB-DEPARTMENTS
# ---------------------------------------------------------
def rerank_sub_with_agent(
    agent_url: str,
    query: str,
    results: List[Dict[str, Any]],
    max_hits_for_agent: int = 8,
    timeout: int = 20,
    session: Optional[requests.Session] = None,
    debug: bool = False,
) -> List[Dict[str, Any]]:
    """
    Re-ranking of departments within one MainDepartment.
    Returns list of hits in format from build_agent_payload()["hits"].
    """

    payload = build_agent_payload(
        query=query,
        results=results,
        max_hits=max_hits_for_agent,
    )

    if debug:
        print("\n[DEBUG] Sub-dept candidates BEFORE LLM rerank:")
        for h in payload["hits"]:
            print(
                f"  {h['number']}. {h['Name']} "
                f"(confidence: {h['confidence']:.4f})"
            )
            if h["processies"]:
                print(
                    f"     processes: "
                    f"{', '.join(h['processies'])}"
                )
        print("\n[DEBUG] Payload sent to sub-dept agent:")
        print(json.dumps(_truncate_payload_for_debug(payload), indent=2, ensure_ascii=False))

    http = session or requests
    resp = http.post(agent_url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    if debug:
        print("\n[DEBUG] Agent response (main-dept):")
        print(json.dumps(_truncate_descs_in_obj(data), indent=2, ensure_ascii=False))

    output = data.get("output", "")
    if isinstance(output, str):
        # Strip markdown code blocks
        output = output.strip()
        if output.startswith("```"):
            output = output.split("```")[1]
            if output.startswith("json"):
                output = output[4:]
        output = output.strip()
        try:
            data = json.loads(output)
        except json.JSONDecodeError:
            pass

    order = data.get("order", [])
    if not isinstance(order, list):
        return payload["hits"]

    hits_by_number = {int(h["number"]): h for h in payload["hits"]}
    ordered_hits: List[Dict[str, Any]] = []
    used = set()

    for n in order:
        try:
            n_int = int(n)
        except (TypeError, ValueError):
            continue
        if n_int in used:
            continue
        h = hits_by_number.get(n_int)
        if h is not None:
            ordered_hits.append(h)
            used.add(n_int)

    for h in payload["hits"]:
        if h["number"] not in used:
            ordered_hits.append(h)

    if debug:
        print("\n[DEBUG] Sub-dept candidates AFTER LLM rerank:")
        for h in ordered_hits:
            print(
                f"  {h['number']}. {h['Name']} "
                f"(confidence: {h['confidence']:.4f})"
            )
            if h["processies"]:
                print(
                    f"     processes: "
                    f"{', '.join(h['processies'])}"
                )

    return ordered_hits


# ---------------------------------------------------------
# DEMO / TEST
# ---------------------------------------------------------
def test_query(user_query: str) -> None:
    """
    Full two-step search + rerank demo:
    1) main department (vector search + agent rerank)
    2) sub-departments within best main dept (vector search + agent rerank)
    Prints everything to console.
    """

    conn = connect_to_iris()
    model = load_model()

    try:
        print("\n========================================")
        print(f"User query: {user_query}")
        print("========================================")

        # 1) vector search on main departments
        main_department_results = search_main_department(
            conn=conn,
            model=model,
            question=user_query,
            top_k=3,
        )

        print("\n[STEP 1] Main departments (raw vector ranking):")
        for i, dept in enumerate(main_department_results, 1):
            print(
                f"  {i}. {dept['MainDepartment']} "
                f"(score: {dept['score']:.4f})"
            )

        # 2) rerank main departments via agent
        reranked_main_hits = rerank_main_with_agent(
            agent_url=AGENT_URL,
            query=user_query,
            results=main_department_results,
            max_hits_for_agent=3,
            debug=True,
        )

        if not reranked_main_hits:
            print("\nNo main department found after reranking.")
            return

        best_main = reranked_main_hits[0]
        best_main_name = best_main["Name"]

        print(
            f"\nChosen main department after rerank: "
            f"{best_main_name} "
            f"(confidence: {best_main['confidence']:.4f})"
        )

        # 3) search within best main department (per-process vector search)
        results = search_within_main_department(
            conn=conn,
            model=model,
            question=user_query,
            main_dept=best_main_name,
            top_k=30,
        )

        print(
            "\n[STEP 2] Top processes in chosen main department "
            "(raw vector ranking):"
        )
        for i, r in enumerate(results[:10], 1):
            print(
                f"  {i}. [{r['Department']}] {r['ProcessName']} "
                f"(score: {r['score']:.4f})"
            )

        # 4) rerank sub-departments via agent
        reranked_dept_hits = rerank_sub_with_agent(
            agent_url=SUB_AGENT_URL,
            query=user_query,
            results=results,
            max_hits_for_agent=5,
            debug=True,
        )

        if not reranked_dept_hits:
            print("\nNo sub-department found after reranking.")
            return

        best_hit = reranked_dept_hits[0]
        final_department = best_hit["Name"]
        final_confidence = best_hit["confidence"]
        final_processes = best_hit["processies"]

        print(
            f"\nFinal best sub-department: {final_department} "
            f"(confidence: {final_confidence:.4f})"
        )
        if final_processes:
            print("Top processes suggested for this department:")
            for p in final_processes:
                print(f"  - {p}")
        else:
            print("No specific processes listed for this department.")

    finally:
        conn.close()


if __name__ == "__main__":
    # Example Czech query:
    test_query("Kdo řeší bezpečnost IT?")