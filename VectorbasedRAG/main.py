#!/usr/bin/env python3
"""
Traditional Vector-Based RAG Pipeline
Follows standard RAG: PDF -> Chunks -> Embeddings -> FAISS -> Similarity Search -> LLM Answer
"""

import time
import os
from create_vectordb import create_vector_db_from_pdf, VectorDatabase
from vector_retrieval import perform_vector_retrieval
from answer_generation import generate_answer_from_chunks
from setup_embeddings import FAISS_INDEX_PATH, TOP_K


def main():
    print("\n" + "="*80)
    print("🎯 Vector-Based RAG Framework - Traditional Approach")
    print("="*80)
    
    overall_start = time.time()
    
    # Configuration
    pdf_url = "https://arxiv.org/pdf/2501.12948.pdf"
    query = "What are the conclusions in this document?"
    index_path = FAISS_INDEX_PATH
    
    # Step 1: Create or load vector database
    print(f"\n📚 Step 1: Vector Database Setup")
    print("-" * 80)
    step1_start = time.time()
    
    # Check if index already exists
    if os.path.exists(index_path):
        print(f"✓ Vector database already exists at: {index_path}")
        db = VectorDatabase()
        db.load_index(index_path)
    else:
        print(f"Creating new vector database...")
        db = create_vector_db_from_pdf(pdf_url=pdf_url, index_path=index_path)
    
    step1_time = time.time() - step1_start
    print(f"✓ Step 1 completed in {step1_time:.1f}s")
    
    # Step 2: Vector similarity search
    print(f"\n🔍 Step 2: Vector Similarity Search")
    print("-" * 80)
    step2_start = time.time()
    
    retriever, retrieved_chunks = perform_vector_retrieval(query, index_path=index_path, top_k=TOP_K)
    
    step2_time = time.time() - step2_start
    print(f"✓ Step 2 completed in {step2_time:.1f}s")
    
    # Step 3: Answer generation
    print(f"\n💬 Step 3: Answer Generation")
    print("-" * 80)
    step3_start = time.time()
    
    result = generate_answer_from_chunks(query, retrieved_chunks)
    answer = result['answer']
    
    step3_time = time.time() - step3_start
    print(f"✓ Step 3 completed in {step3_time:.1f}s")
    
    # Display final answer
    print(f"\n{'='*80}")
    print(f"✅ Final Answer:")
    print(f"{'='*80}")
    print(f"\n{answer}")
    
    # Summary metrics
    overall_time = time.time() - overall_start
    
    print(f"\n{'='*80}")
    print(f"📊 Performance Metrics - Vector-Based RAG")
    print(f"{'='*80}")
    print(f"\n⏱️  Timing:")
    print(f"   Step 1 (DB Setup):           {step1_time:.1f}s")
    print(f"   Step 2 (Retrieval):          {step2_time:.1f}s")
    print(f"   Step 3 (Answer Generation):  {step3_time:.1f}s")
    print(f"   ────────────────────────────────")
    print(f"   Total:                       {overall_time:.1f}s ({overall_time/60:.2f}m)")
    
    print(f"\n📈 Resource Usage:")
    print(f"   Chunks Stored:               {len(db.documents)}")
    print(f"   Chunks Retrieved (top-k):    {result['num_chunks_used']}")
    print(f"   Context Size:                {result['context_size']} chars")
    print(f"   Prompt Size:                 {result['prompt_size']} chars")
    
    print(f"\n✨ Vector-Based RAG pipeline complete!")
    
    return {
        "answer": answer,
        "timing": {
            "step1": step1_time,
            "step2": step2_time,
            "step3": step3_time,
            "total": overall_time
        },
        "metrics": {
            "chunks_stored": len(db.documents),
            "chunks_retrieved": result['num_chunks_used'],
            "context_size": result['context_size'],
            "prompt_size": result['prompt_size']
        },
        "retrieved_chunks": retrieved_chunks
    }


if __name__ == "__main__":
    main()
