from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import iris
from sentence_transformers import SentenceTransformer
import csv
from pathlib import Path
import json
from advanced_search import perform_advanced_search, perform_ifind_search

app = FastAPI(
    title="Vector DB Search API",
    description="API for searching hospital processes using vector similarity",
    version="1.0.0"
)

# Database configuration
IRIS_HOST = "localhost"
IRIS_PORT = 32782
IRIS_NAMESPACE = "DEMO"
IRIS_USER = "_SYSTEM"
IRIS_PASSWORD = "ISCDEMO"
MODEL_NAME = 'intfloat/multilingual-e5-large'
TABLE_NAME = "Hospital.ProcessVectors"

# Response models
class SearchResult(BaseModel):
    department: str
    process_name: str
    description: str
    source_file: str
    similarity_score: Optional[float] = None

class SearchResponse(BaseModel):
    status: str
    query: str
    results_count: int
    results: List[SearchResult]
    execution_time: Optional[float] = None

class DepartmentContext(BaseModel):
    department: str
    process_name: str
    description: str
    contact_email: Optional[str] = None
    phone: Optional[str] = None
    similarity_score: Optional[float] = None

class ReorderRequest(BaseModel):
    query: str
    results: List[SearchResult]
    reorder_prompt: Optional[str] = None

class ReorderedResponse(BaseModel):
    status: str
    query: str
    original_count: int
    reordered_results: List[DepartmentContext]
    execution_time: Optional[float] = None

class ErrorResponse(BaseModel):
    status: str
    error: str
    details: Optional[str] = None

# Initialize model once at startup
@app.on_event("startup")
async def startup_event():
    global model
    try:
        model = SentenceTransformer(MODEL_NAME)
        print(f"Model '{MODEL_NAME}' loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

def get_db_connection():
    """Get database connection"""
    return iris.connect(IRIS_HOST, IRIS_PORT, IRIS_NAMESPACE, IRIS_USER, IRIS_PASSWORD)

def load_department_contexts() -> Dict[str, List[Dict[str, Any]]]:
    """
    Load department context information from CSV files.
    Returns a dictionary mapping department names to their context data.
    """
    workspace_root = Path(__file__).parent
    department_contexts = {}
    
    # Look for all CSV files in the workspace
    csv_files = list(workspace_root.glob("*.csv"))
    
    for csv_file in csv_files:
        try:
            with open(csv_file, 'r', encoding='utf-8', newline='') as f:
                reader = csv.DictReader(f)
                if reader and reader.fieldnames and 'oddeleni' in reader.fieldnames:
                    # This CSV has department information
                    for row in reader:
                        dept_name = row.get('oddeleni', '').strip()
                        if dept_name:
                            if dept_name not in department_contexts:
                                department_contexts[dept_name] = []
                            
                            context_data = {
                                'department': dept_name,
                                'process_name': row.get('proces', '').strip(),
                                'description': row.get('popis_procesu', '').strip(),
                                'contact_email': row.get('email', '').strip(),
                                'phone': row.get('telephone_number', '').strip(),
                                'source_file': csv_file.name
                            }
                            department_contexts[dept_name].append(context_data)
        except Exception as e:
            print(f"Error reading {csv_file}: {e}")
            continue
    
    return department_contexts

def get_context_for_results(results: List[SearchResult], department_contexts: Dict[str, List[Dict[str, Any]]]) -> List[DepartmentContext]:
    """
    Enrich search results with context from CSV files.
    """
    enriched_results = []
    
    for result in results:
        dept_name = result.department
        
        if dept_name in department_contexts:
            # Find the best matching context for this department
            contexts = department_contexts[dept_name]
            # Try to find one that matches the process name
            matching_context = None
            for ctx in contexts:
                if ctx['process_name'].lower() == result.process_name.lower():
                    matching_context = ctx
                    break
            
            # Use first context if no process name match found
            if not matching_context and contexts:
                matching_context = contexts[0]
            
            if matching_context:
                enriched = DepartmentContext(
                    department=matching_context['department'],
                    process_name=matching_context['process_name'],
                    description=matching_context['description'],
                    contact_email=matching_context['contact_email'],
                    phone=matching_context['phone'],
                    similarity_score=result.similarity_score
                )
                enriched_results.append(enriched)
        else:
            # Fallback: create a context from the search result
            enriched = DepartmentContext(
                department=result.department,
                process_name=result.process_name,
                description=result.description,
                similarity_score=result.similarity_score
            )
            enriched_results.append(enriched)
    
    return enriched_results

@app.post("/search", 
         response_model=SearchResponse,
         responses={500: {"model": ErrorResponse}})
async def search_endpoint(
    prompt: str = Query(..., description="Search query (e.g., 'Who handles IT security?')"),
    top_k: int = Query(3, description="Number of top results to return", ge=1, le=50)
):
    """
    Search hospital processes using vector similarity
    
    - **prompt**: Search prompt (required)
    - **top_k**: Number of top results to return (default: 3, max: 50)
    """
    import time
    start_time = time.time()
    
    try:
        # Prepare query with E5 prefix
        formatted_query = f"query: {prompt}"
        
        # Generate vector embedding
        query_vector = model.encode(formatted_query, normalize_embeddings=True).tolist()
        query_vector_str = str(query_vector)

        # Connect to database and execute search
        conn = get_db_connection()
        cursor = conn.cursor()
        
        search_sql = f"""
        SELECT TOP {top_k} Department, ProcessName, Description, SourceFile, VECTOR_DOT_PRODUCT(ProcessVector, TO_VECTOR(?, DOUBLE)) as Score
        FROM {TABLE_NAME}
        ORDER BY Score DESC
        """

        cursor.execute(search_sql, [query_vector_str])
        db_results = cursor.fetchall()
        conn.close()

        # Format results
        results = []
        for row in db_results:
            # Handle score conversion safely
            try:
                score = float(row[4])
            except (ValueError, TypeError, IndexError):
                score = 0.0

            result = SearchResult(
                department=row[0] or "Unknown",
                process_name=row[1] or "Unknown",
                description=row[2] or "No description available",
                source_file=row[3] or "Unknown",
                similarity_score=score
            )
            results.append(result)

        execution_time = time.time() - start_time
        
        return SearchResponse(
            status="success",
            query=prompt,
            results_count=len(results),
            results=results,
            execution_time=round(execution_time, 3)
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                status="error",
                error="Search failed",
                details=str(e)
            ).model_dump()
        )

@app.post("/reorder",
         response_model=ReorderedResponse,
         responses={500: {"model": ErrorResponse}})
async def reorder_endpoint(request: ReorderRequest):
    """
    Reorder search results by enriching with department context and preparing for LLM reranking.
    
    This endpoint:
    1. Takes search results from /search endpoint
    2. Enriches them with department context data from CSV files
    3. Returns enriched results ready for LLM-based reranking
    
    - **query**: Original search query
    - **results**: List of SearchResult objects from /search endpoint
    - **reorder_prompt**: Optional custom prompt for the LLM reranking step
    """
    import time
    start_time = time.time()
    
    try:
        # Load department contexts from CSV files
        department_contexts = load_department_contexts()
        
        # Enrich results with context
        enriched_results = get_context_for_results(request.results, department_contexts)
        
        execution_time = time.time() - start_time
        
        return ReorderedResponse(
            status="success",
            query=request.query,
            original_count=len(request.results),
            reordered_results=enriched_results,
            execution_time=round(execution_time, 3)
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                status="error",
                error="Reordering failed",
                details=str(e)
            ).model_dump()
        )

@app.post("/search-with-reorder",
         response_model=ReorderedResponse,
         responses={500: {"model": ErrorResponse}})
async def search_with_reorder_endpoint(
    prompt: str = Query(..., description="Search query"),
    top_k: int = Query(5, description="Number of results to retrieve", ge=1, le=50)
):
    """
    Combined endpoint: Search + Reorder in one call.
    
    This is a convenience endpoint that combines /search and /reorder operations.
    Returns enriched and context-enhanced results.
    
    - **prompt**: Search query (required)
    - **top_k**: Number of results to retrieve before enrichment (default: 5, max: 50)
    """
    import time
    start_time = time.time()
    
    try:
        # Step 1: Perform initial search
        formatted_query = f"query: {prompt}"
        query_vector = model.encode(formatted_query, normalize_embeddings=True).tolist()
        query_vector_str = str(query_vector)

        conn = get_db_connection()
        cursor = conn.cursor()
        
        search_sql = f"""
        SELECT TOP {top_k} Department, ProcessName, Description, SourceFile, VECTOR_DOT_PRODUCT(ProcessVector, TO_VECTOR(?, DOUBLE)) as Score
        FROM {TABLE_NAME}
        ORDER BY Score DESC
        """

        cursor.execute(search_sql, [query_vector_str])
        db_results = cursor.fetchall()
        conn.close()

        # Format search results
        results = []
        for row in db_results:
            try:
                score = float(row[4])
            except (ValueError, TypeError, IndexError):
                score = 0.0

            result = SearchResult(
                department=row[0] or "Unknown",
                process_name=row[1] or "Unknown",
                description=row[2] or "No description available",
                source_file=row[3] or "Unknown",
                similarity_score=score
            )
            results.append(result)

        # Step 2: Enrich results with context
        department_contexts = load_department_contexts()
        enriched_results = get_context_for_results(results, department_contexts)
        
        execution_time = time.time() - start_time
        
        return ReorderedResponse(
            status="success",
            query=prompt,
            original_count=len(results),
            reordered_results=enriched_results,
            execution_time=round(execution_time, 3)
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                status="error",
                error="Search with reorder failed",
                details=str(e)
            ).model_dump()
        )

@app.post("/advanced-search", responses={500: {"model": ErrorResponse}})
async def advanced_search_endpoint(
    prompt: str = Query(..., description="Search query"),
    debug: bool = Query(False, description="Enable debug output")
):
    """
    Perform advanced two-step search with agent reranking.
    """
    import time
    start_time = time.time()
    
    try:
        conn = get_db_connection()
        result = perform_advanced_search(conn, model, prompt, debug=debug)
        conn.close()
        
        execution_time = time.time() - start_time
        
        return {
            "status": "success",
            "query": prompt,
            "result": result,
            "execution_time": round(execution_time, 3)
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                status="error",
                error="Advanced search failed",
                details=str(e)
            ).model_dump()
        )


@app.post("/search-ifind", responses={500: {"model": ErrorResponse}})
async def search_ifind_endpoint(
    prompt: str = Query(..., description="Search query"),
    debug: bool = Query(False, description="Enable debug output")
):
    """
    Perform search using iFind (text search) followed by agent reranking.
    """
    import time
    start_time = time.time()
    
    try:
        conn = get_db_connection()
        result = perform_ifind_search(conn, prompt, debug=debug)
        conn.close()
        
        execution_time = time.time() - start_time
        
        return {
            "status": "success",
            "query": prompt,
            "result": result,
            "execution_time": round(execution_time, 3)
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                status="error",
                error="iFind search failed",
                details=str(e)
            ).model_dump()
        )


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        conn = get_db_connection()
        conn.close()
        return {
            "status": "healthy",
            "database": "connected",
            "model": "loaded"
        }
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "database": "disconnected",
                "error": str(e)
            }
        )

@app.get("/")
async def root():
    return {
        "message": "Vector DB Search API",
        "version": "1.0.0",
        "endpoints": {
            "search": "/search?prompt=your_query&top_k=5 (POST) - Vector similarity search only",
            "reorder": "/reorder (POST) - Enrich search results with context and prepare for LLM reranking",
            "search_with_reorder": "/search-with-reorder?prompt=your_query&top_k=5 (POST) - Combined search + enrich in one call",
            "search_ifind": "/search-ifind?prompt=your_query (POST) - iFind text search + agent reranking",
            "health": "/health (GET)",
            "docs": "/docs"
        },
        "workflow": {
            "option_1": "POST /search -> POST /reorder (separate calls, more control)",
            "option_2": "POST /search-with-reorder (single call, simpler)"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
