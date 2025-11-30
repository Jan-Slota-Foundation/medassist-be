import requests
import json
import copy
from typing import Any, Dict, List, Optional
from sentence_transformers import SentenceTransformer

# Constants
MAIN_DEPT_TABLE = "Hospital.MainDeptVectors"
PROCESS_TABLE = "Hospital.ProcessVectors"
AGENT_URL = "https://mnau.app.n8n.cloud/webhook/ranker-oddeleni"

def _shorten_text(s: Optional[str], max_chars: int = 200) -> Optional[str]:
    if s is None:
        return s
    s = str(s)
    if len(s) <= max_chars:
        return s
    return s[:max_chars].rstrip() + "..."

def _truncate_payload_for_debug(payload: Dict[str, Any], max_chars: int = 200) -> Dict[str, Any]:
    p = copy.deepcopy(payload)
    hits = p.get("hits")
    if isinstance(hits, list):
        for h in hits:
            if isinstance(h, dict) and "description" in h:
                h["description"] = _shorten_text(h.get("description"), max_chars)
    return p

def _truncate_descs_in_obj(obj: Any, max_chars: int = 200) -> Any:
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

def search_main_department(
    conn,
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

def search_within_main_department(
    conn,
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
    FROM {PROCESS_TABLE}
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

def build_agent_payload_main(
    query: str,
    results: List[Dict[str, Any]],
    max_hits: int = 5,
) -> Dict[str, Any]:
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

def build_agent_payload(
    query: str,
    results: List[Dict[str, Any]],
    max_hits: int = 8,
    max_processes_per_hit: int = 4,
    max_desc_chars: int = 400,
) -> Dict[str, Any]:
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
        score = float(r.get("score") or 0.0)
        if score > g["confidence"]:
            g["confidence"] = score

        if not g["description"]:
            desc = (r.get("Description") or "").replace("\n", " ").strip()
            if desc:
                if len(desc) > max_desc_chars:
                    desc = desc[:max_desc_chars] + "..."
                g["description"] = desc

        proc_name = (r.get("ProcessName") or "").strip()
        if proc_name and proc_name not in g["processies"]:
            if len(g["processies"]) < max_processes_per_hit:
                g["processies"].append(proc_name)

    hits = sorted(
        grouped.values(),
        key=lambda h: h["confidence"],
        reverse=True,
    )[:max_hits]

    for idx, h in enumerate(hits, start=1):
        h["number"] = idx

    payload = {
        "query": query,
        "hits": hits,
    }
    return payload

def rerank_main_with_agent(
    agent_url: str,
    query: str,
    results: List[Dict[str, Any]],
    max_hits_for_agent: int = 5,
    timeout: int = 20,
    session: Optional[requests.Session] = None,
    debug: bool = False,
) -> List[Dict[str, Any]]:
    payload = build_agent_payload_main(
        query=query,
        results=results,
        max_hits=max_hits_for_agent,
    )

    if debug:
        print("\n[DEBUG] Main-dept candidates BEFORE LLM rerank:")
        for h in payload["hits"]:
            print(f"  {h['number']}. {h['Name']} (confidence: {h['confidence']:.4f})")

    http = session or requests
    resp = http.post(agent_url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    if debug:
        print("\n[DEBUG] Agent response (main-dept):")
        print(json.dumps(_truncate_descs_in_obj(data), indent=2, ensure_ascii=False))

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

    return ordered_hits

def rerank_sub_with_agent(
    agent_url: str,
    query: str,
    results: List[Dict[str, Any]],
    max_hits_for_agent: int = 8,
    timeout: int = 20,
    session: Optional[requests.Session] = None,
    debug: bool = False,
) -> List[Dict[str, Any]]:
    payload = build_agent_payload(
        query=query,
        results=results,
        max_hits=max_hits_for_agent,
    )

    if debug:
        print("\n[DEBUG] Sub-dept candidates BEFORE LLM rerank:")
        for h in payload["hits"]:
            print(f"  {h['number']}. {h['Name']} (confidence: {h['confidence']:.4f})")

    http = session or requests
    resp = http.post(agent_url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    if debug:
        print("\n[DEBUG] Agent response (sub-dept):")
        print(json.dumps(_truncate_descs_in_obj(data), indent=2, ensure_ascii=False))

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

    return ordered_hits

def perform_advanced_search(
    conn,
    model: SentenceTransformer,
    query: str,
    agent_url: str = AGENT_URL,
    debug: bool = False
) -> Dict[str, Any]:
    """
    Executes the full two-step search pipeline:
    1. Search Main Departments -> Rerank
    2. Search Processes in best Main Dept -> Rerank
    """
    # 1. Main Dept Search
    main_results = search_main_department(conn, model, query, top_k=3)
    
    # 2. Rerank Main Dept
    reranked_main = rerank_main_with_agent(
        agent_url=agent_url,
        query=query,
        results=main_results,
        max_hits_for_agent=3,
        debug=debug
    )
    
    if not reranked_main:
        return {"error": "No main department found"}
        
    best_main = reranked_main[0]
    best_main_name = best_main["Name"]
    
    # 3. Process Search
    process_results = search_within_main_department(
        conn, model, query, best_main_name, top_k=30
    )
    
    # 4. Rerank Processes
    reranked_processes = rerank_sub_with_agent(
        agent_url=agent_url,
        query=query,
        results=process_results,
        max_hits_for_agent=5,
        debug=debug
    )
    
    if not reranked_processes:
        return {"error": "No sub-department found", "main_department": best_main}

    best_process = reranked_processes[0]
    
    return {
        "main_department": best_main,
        "best_sub_department": best_process,
        "all_sub_departments": reranked_processes
    }

def search_process_ifind(
    conn,
    query: str,
    top_k: int = 30,
) -> List[Dict[str, Any]]:
    """
    Text search over Hospital.ProcessVectors using iFind.
    """
    cursor = conn.cursor()
    
    # iFind search query
    sql = f"""
    SELECT TOP {top_k}
        MainDepartment,
        Department,
        ProcessName,
        Description,
        SourceFile
    FROM {PROCESS_TABLE}
    WHERE %ID %FIND search_index(ProcessDescIdx, ?)
    """

    try:
        cursor.execute(sql, [query])
        rows = cursor.fetchall()
    except Exception as e:
        print(f"iFind search failed: {e}")
        return []

    # iFind doesn't return a score by default in this simple query, 
    # so we assign a default score or maybe we can get rank?
    # For now, we'll just use a placeholder score since we are reranking anyway.
    return [
        {
            "MainDepartment": row[0],
            "Department": row[1],
            "ProcessName": row[2],
            "Description": row[3],
            "SourceFile": row[4],
            "score": 1.0, # Placeholder score
        }
        for row in rows
    ]

def perform_ifind_search(
    conn,
    query: str,
    agent_url: str = AGENT_URL,
    debug: bool = False
) -> Dict[str, Any]:
    """
    Executes the search pipeline using iFind + Rerank:
    1. Search Processes using iFind -> Rerank
    """
    # 1. Process Search (iFind)
    process_results = search_process_ifind(
        conn, query, top_k=30
    )
    
    if not process_results:
        return {"error": "No results found with iFind"}

    # 2. Rerank Processes
    reranked_processes = rerank_sub_with_agent(
        agent_url=agent_url,
        query=query,
        results=process_results,
        max_hits_for_agent=5,
        debug=debug
    )
    
    if not reranked_processes:
        return {"error": "No sub-department found after reranking", "raw_results": process_results[:5]}

    best_process = reranked_processes[0]
    
    return {
        "best_sub_department": best_process,
        "all_sub_departments": reranked_processes
    }

