from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import iris
from sentence_transformers import SentenceTransformer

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
            "search": "/search?prompt=your_query&top_k=3 (GET)",
            "health": "/health (GET)",
            "docs": "/docs"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
