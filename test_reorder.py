"""
Test script for the reorder feature
This demonstrates how to use the new reorder endpoint workflow
"""
import json
from pathlib import Path

# Simulate the reorder workflow without running the server
from server import (
    SearchResult, 
    load_department_contexts, 
    get_context_for_results
)

def test_reorder_workflow():
    """Test the reordering workflow"""
    
    # Example search results (as if returned from /search endpoint)
    example_results = [
        SearchResult(
            department="Odd­ělení spisové služby",
            process_name="Spisová služba",
            description="Vede archiv OPV - a to zejména archiv smluv",
            source_file="unknown",
            similarity_score=0.8416
        ),
        SearchResult(
            department="Sekretariát OPZ",
            process_name="Spisová služba",
            description="Počítá je vedena ve dvou knihách",
            source_file="unknown",
            similarity_score=0.8412
        ),
        SearchResult(
            department="Personální oddělení",
            process_name="Personální a mzdový systém (PMS)",
            description="Zadává pracovní údaje do PMS",
            source_file="unknown",
            similarity_score=0.8350
        ),
    ]
    
    print("=" * 80)
    print("REORDER WORKFLOW TEST")
    print("=" * 80)
    
    print("\n1. INITIAL SEARCH RESULTS (from /search endpoint):")
    print("-" * 80)
    for i, result in enumerate(example_results, 1):
        print(f"{i}. {result.department} | {result.process_name}")
        print(f"   Score: {result.similarity_score:.4f}")
        print()
    
    # Load department contexts
    print("\n2. LOADING DEPARTMENT CONTEXT (from CSV files)...")
    print("-" * 80)
    department_contexts = load_department_contexts()
    print(f"Loaded context for {len(department_contexts)} departments")
    print()
    
    # Enrich results
    print("\n3. ENRICHING RESULTS WITH CONTEXT...")
    print("-" * 80)
    enriched_results = get_context_for_results(example_results, department_contexts)
    
    for i, result in enumerate(enriched_results, 1):
        print(f"{i}. DEPARTMENT: {result.department}")
        print(f"   Process: {result.process_name}")
        print(f"   Description: {result.description[:100]}...")
        if result.contact_email:
            print(f"   Contact Email: {result.contact_email}")
        if result.phone:
            print(f"   Phone: {result.phone}")
        print(f"   Similarity Score: {result.similarity_score:.4f}")
        print()
    
    print("\n4. READY FOR LLM RERANKING!")
    print("-" * 80)
    print("The enriched results are now ready to be sent to an LLM for final reranking.")
    print("Each result includes:")
    print("  - Complete department context (contact info, process details)")
    print("  - Original similarity score")
    print("  - Full description from CSV data")
    print()
    print("The LLM can now consider:")
    print("  - Original vector similarity")
    print("  - Department expertise and relevance")
    print("  - Contact information accuracy")
    print("  - Process completeness")
    print()

if __name__ == "__main__":
    test_reorder_workflow()
